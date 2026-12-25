"""Krea 2 inference backend.

The model modules come from ``diffusers``. The sampling loop is explicit so that an experiment can start or stop at
an arbitrary sigma and can use a different transformer on each segment. With a full native schedule the loop performs
the same operations as ``diffusers.Krea2Pipeline``.

Conventions
-----------
* ``sigma`` is flow time: 1 is noise, 0 is data.
* ``guidance`` uses the Krea convention ``v = cond + guidance * (cond - uncond)``. The common CFG scale used by other
  tools is ``1 + guidance``. ``guidance = 0`` disables the unconditional pass.
* Text conditioning has shape ``(batch, 512, 12, 2560)`` with a boolean mask of shape ``(batch, 512)``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

TAP_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
VAE_SCALE = 8
PATCH = 2
PIXELS_PER_TOKEN = VAE_SCALE * PATCH
LATENT_CHANNELS = 16

# Krea's schedule interpolates mu linearly in image-token count between a 256 px and a 1280 px square.
MU_SEQ_RANGE = (256, 6400)
MU_RANGE = (0.5, 1.15)


@dataclass(frozen=True)
class SamplingConfig:
    """One sampling configuration. ``mu=None`` selects the resolution-dependent shift."""

    steps: int
    guidance: float
    mu: float | None
    width: int = 1024
    height: int = 1024

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"steps must be positive, got {self.steps}")
        if self.guidance < 0:
            raise ValueError(f"guidance must be non-negative, got {self.guidance}")
        if self.width % PIXELS_PER_TOKEN or self.height % PIXELS_PER_TOKEN:
            raise ValueError(f"width and height must be multiples of {PIXELS_PER_TOKEN}")

    @property
    def standard_cfg_scale(self) -> float:
        return 1.0 + self.guidance

    @property
    def image_seq_len(self) -> int:
        return (self.width // PIXELS_PER_TOKEN) * (self.height // PIXELS_PER_TOKEN)

    @property
    def resolved_mu(self) -> float:
        return resolution_mu(self.image_seq_len) if self.mu is None else self.mu

    def sigmas(self) -> torch.Tensor:
        return shifted_sigmas(self.steps, self.resolved_mu)


# Settings that the krea-ai/krea-2 README gives for each checkpoint. Raw is trained for up to 1K and Turbo for 1K to
# 2K, so 1024 px is inside both ranges and gives both models the same number of image tokens.
NATIVE_CONFIGS = {
    "raw": SamplingConfig(steps=52, guidance=3.5, mu=None),
    "turbo": SamplingConfig(steps=8, guidance=0.0, mu=1.15),
}


def resolution_mu(image_seq_len: int) -> float:
    (x1, x2), (y1, y2) = MU_SEQ_RANGE, MU_RANGE
    return y1 + (y2 - y1) * (image_seq_len - x1) / (x2 - x1)


def shifted_sigmas(steps: int, mu: float) -> torch.Tensor:
    """Return ``steps + 1`` sigmas from 1 to 0."""
    t = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float64)
    shifted = math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0))
    return torch.cat([shifted, shifted.new_zeros(1)]).to(torch.float32)


def split_sigmas(sigmas: torch.Tensor, boundary: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a schedule at ``boundary``. The boundary becomes the end of the first part and the start of the second.

    Use this to hand a trajectory from one model to another at an equal noise level. The step index is not a valid
    hand-over coordinate because Raw and Turbo use different time shifts.
    """
    if not float(sigmas[-1]) < boundary < float(sigmas[0]):
        raise ValueError(f"boundary {boundary} is outside the open interval ({sigmas[-1]}, {sigmas[0]})")
    edge = sigmas.new_tensor([boundary])
    return torch.cat([sigmas[sigmas > edge], edge]), torch.cat([edge, sigmas[sigmas < edge]])


def handover_segments(first: torch.Tensor, second: torch.Tensor, steps: int) -> list[torch.Tensor]:
    """Cut the schedule ``first`` at the ends of the first ``steps`` steps of ``second``.

    Every boundary is inserted into ``first`` as an extra sigma, so no boundary is moved to a neighboring step. Runs
    with different ``steps`` therefore share their trajectory exactly up to the smaller hand-over.
    """
    if not 1 <= steps < len(second) - 1:
        raise ValueError(f"the hand-over must leave both models at least one step, got {steps}")
    segments, rest = [], first
    for boundary in second[1 : steps + 1]:
        head, rest = split_sigmas(rest, float(boundary))
        segments.append(head)
    return segments


@dataclass(frozen=True)
class TextConditioning:
    embeds: torch.Tensor
    mask: torch.Tensor

    def __post_init__(self) -> None:
        if self.embeds.ndim != 4 or self.mask.shape != self.embeds.shape[:2] or self.mask.dtype != torch.bool:
            raise ValueError(
                "expected embeds (batch, tokens, layers, dim) and a boolean mask (batch, tokens), got "
                f"{tuple(self.embeds.shape)} and {tuple(self.mask.shape)} {self.mask.dtype}"
            )

    def expand(self, batch: int) -> TextConditioning:
        if self.embeds.shape[0] == batch:
            return self
        if self.embeds.shape[0] != 1:
            raise ValueError(f"cannot expand a batch of {self.embeds.shape[0]} to {batch}")
        return TextConditioning(self.embeds.expand(batch, -1, -1, -1), self.mask.expand(batch, -1))

    def to(self, device: torch.device | str) -> TextConditioning:
        return TextConditioning(self.embeds.to(device), self.mask.to(device))

    @staticmethod
    def cat(items: Sequence[TextConditioning]) -> TextConditioning:
        return TextConditioning(torch.cat([i.embeds for i in items]), torch.cat([i.mask for i in items]))


def initial_noise(seeds: Sequence[int], config: SamplingConfig, dtype: torch.dtype, device) -> torch.Tensor:
    """Return packed noise. Each image has its own CPU generator, so a seed does not depend on batching or GPU."""
    h, w = config.height // VAE_SCALE, config.width // VAE_SCALE
    noise = torch.stack(
        [torch.randn(LATENT_CHANNELS, h, w, generator=torch.Generator("cpu").manual_seed(seed)) for seed in seeds]
    )
    return pack_latents(noise).to(device=device, dtype=dtype)


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    b, c, h, w = latents.shape
    x = latents.view(b, c, h // PATCH, PATCH, w // PATCH, PATCH).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h // PATCH) * (w // PATCH), c * PATCH * PATCH)


def unpack_latents(packed: torch.Tensor, config: SamplingConfig) -> torch.Tensor:
    b, _, c = packed.shape
    h, w = config.height // PIXELS_PER_TOKEN, config.width // PIXELS_PER_TOKEN
    x = packed.view(b, h, w, c // PATCH**2, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, c // PATCH**2, h * PATCH, w * PATCH)


def position_ids(text_len: int, config: SamplingConfig, device) -> torch.Tensor:
    h, w = config.height // PIXELS_PER_TOKEN, config.width // PIXELS_PER_TOKEN
    image = torch.zeros(h, w, 3, device=device)
    image[..., 1] = torch.arange(h, device=device)[:, None]
    image[..., 2] = torch.arange(w, device=device)[None, :]
    return torch.cat([torch.zeros(text_len, 3, device=device), image.reshape(h * w, 3)])


@torch.no_grad()
def denoise(
    transformer: torch.nn.Module,
    latents: torch.Tensor,
    sigmas: torch.Tensor,
    config: SamplingConfig,
    cond: TextConditioning,
    uncond: TextConditioning | None = None,
    on_step: Callable[[int, float, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Integrate the flow ODE with Euler steps along ``sigmas``. The schedule can be a segment.

    Each step calls ``transformer`` with ``cond`` and then, if guided, with ``uncond``. Conditioning that is already on
    the device is passed without a copy. Intervention wrappers depend on both properties.

    ``on_step`` receives the step index, the sigma at the start of the step and the guided velocity.
    """
    guided = config.guidance > 0
    if guided and uncond is None:
        raise ValueError("guidance > 0 requires unconditional text conditioning")
    batch, dtype, device = latents.shape[0], latents.dtype, latents.device
    sigmas = sigmas.to(device=device, dtype=torch.float32)

    def velocity(text: TextConditioning, sigma: torch.Tensor) -> torch.Tensor:
        return transformer(
            hidden_states=latents,
            encoder_hidden_states=text.embeds,
            encoder_attention_mask=text.mask,
            timestep=sigma.expand(batch).to(dtype),
            position_ids=position_ids(text.embeds.shape[1], config, device),
            return_dict=False,
        )[0]

    cond = cond.to(device).expand(batch)
    uncond = uncond.to(device).expand(batch) if guided else None
    for i in range(len(sigmas) - 1):
        v = velocity(cond, sigmas[i])
        if guided:
            v = v + config.guidance * (v - velocity(uncond, sigmas[i]))
        if on_step is not None:
            on_step(i, float(sigmas[i]), v)
        latents = (latents.float() + (sigmas[i + 1] - sigmas[i]) * v).to(dtype)
    return latents


class WeightFormatError(ValueError):
    """The checkpoint is quantized, incomplete or not a Krea 2 transformer."""


def resolve_weight_files(source: str | Path) -> list[Path]:
    """Accept one safetensors file, a transformer folder, or a diffusers model folder."""
    path = Path(source).expanduser()
    if path.is_file():
        return [path]
    for folder in (path / "transformer", path):
        files = sorted(folder.glob("*.safetensors"))
        if files:
            return files
    raise FileNotFoundError(f"no safetensors files found at {path}")


QUANTIZATION_MARKERS = ("scale_weight", "scaled_fp8", "comfy_quant", "weight_scale", "SCB", "quant_state")


def inspect_weights(files: Sequence[Path], allow_scaled_fp8: bool = False) -> dict[str, int]:
    """Read only the headers. Return the parameter count for each storage dtype and reject quantized files.

    ``allow_scaled_fp8`` accepts ComfyUI's scaled FP8 layout, which ``expand_scaled_fp8`` can read.
    """
    from safetensors import safe_open

    counts: dict[str, int] = {}
    allowed = {"BF16", "F16", "F32"}
    for file in files:
        with safe_open(file, framework="pt") as handle:
            for key in handle.keys():
                if key.endswith(QUANTIZATION_MARKERS):
                    if allow_scaled_fp8 and key.endswith((".weight_scale", ".comfy_quant")):
                        allowed |= {"F8_E4M3"}
                        continue
                    raise WeightFormatError(f"{file.name} is quantized: found {key}")
                view = handle.get_slice(key)
                counts[view.get_dtype()] = counts.get(view.get_dtype(), 0) + math.prod(view.get_shape())
    unsupported = set(counts) - allowed
    if unsupported:
        raise WeightFormatError(f"unsupported storage dtypes {sorted(unsupported)}; use BF16 or F32 weights")
    return counts


def expand_scaled_fp8(state: dict[str, torch.Tensor], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Expand ComfyUI scaled FP8 weights with ``weight * weight_scale``. The FP8 rounding error remains."""
    result = {}
    for key, value in state.items():
        if key.endswith((".weight_scale", ".comfy_quant")):
            continue
        if value.dtype == torch.float8_e4m3fn:
            settings = state.get(f"{key.removesuffix('.weight')}.comfy_quant")
            layout = json.loads(bytes(settings.cpu().tolist()).rstrip(b"\0 ")) if settings is not None else {}
            if layout.get("format") != "float8_e4m3fn" or f"{key}_scale" not in state:
                raise WeightFormatError(f"{key} does not use the supported scaled FP8 layout: {layout}")
            value = value.to(torch.float32) * state[f"{key}_scale"].to(torch.float32)
        result[key] = value.to(dtype)
    return result


def sha256_file(path: Path, use_cache: bool = True) -> str:
    """Hash a file. The cache is keyed by path, size and modification time and stays in the ignored ``runs`` folder."""
    stat = path.stat()
    key = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    cache_file = Path(__file__).resolve().parents[2] / "runs" / "sha256.json"
    cache = json.loads(cache_file.read_text()) if use_cache and cache_file.exists() else {}
    if key in cache:
        return cache[key]
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    if use_cache:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({**cache, key: digest}, indent=1))
    return digest


def component_record(
    name: str, source: str, files: Sequence[Path], compute_dtype: torch.dtype, allow_scaled_fp8: bool = False
) -> dict:
    """Describe one model component for the run manifest.

    One file is identified by its SHA-256. Several files are identified by the SHA-256 of their sorted
    ``name digest`` lines. A local source is recorded by its last path part, because records are published.
    """
    local = Path(source).expanduser()
    precision = "+".join(sorted(inspect_weights(files, allow_scaled_fp8))).lower()
    digests = [f"{file.name} {sha256_file(file)}\n" for file in sorted(files)]
    combined = digests[0].split()[1] if len(digests) == 1 else hashlib.sha256("".join(digests).encode()).hexdigest()
    return {
        "name": name,
        "source": f"local:{local.name}" if local.exists() else source,
        "sha256": combined,
        "precision": precision,
        "compute_dtype": str(compute_dtype).removeprefix("torch."),
    }


def local_model(source: str, subfolder: str | None = None, allow_download: bool = False) -> Path:
    """Return a local file or folder. Fetch a Hugging Face repository id only when ``allow_download`` is set."""
    path = Path(source).expanduser()
    if path.is_file():
        return path
    if not path.is_dir():
        if not allow_download:
            raise FileNotFoundError(f"{source} is not a local file or folder, and downloads are disabled")
        from huggingface_hub import snapshot_download

        prefix = f"{subfolder}/" if subfolder else ""
        path = Path(snapshot_download(source, allow_patterns=[prefix + p for p in ("*.json", "*.safetensors", "*.txt")]))
    return path / subfolder if subfolder and (path / subfolder).is_dir() else path


def load_transformer(source: str | Path, device="cuda", dtype=torch.bfloat16, model_config: dict | None = None):
    """Load a full-precision Krea 2 transformer from original, ComfyUI or diffusers tensor names."""
    from diffusers import Krea2Transformer2DModel
    from diffusers.loaders.single_file_utils import convert_krea2_transformer_checkpoint_to_diffusers
    from safetensors.torch import load_file

    files = resolve_weight_files(source)
    inspect_weights(files)
    with torch.device("meta"):
        model = Krea2Transformer2DModel(**(model_config or {}))
    state: dict[str, torch.Tensor] = {}
    for file in files:
        part = load_file(file, device=str(device))
        state.update({k: part.pop(k).to(dtype) for k in list(part)})
    if any(key.removeprefix("model.diffusion_model.").startswith("txtfusion.") for key in state):
        state = convert_krea2_transformer_checkpoint_to_diffusers(state)
    expected = model.state_dict()
    missing, extra = expected.keys() - state.keys(), state.keys() - expected.keys()
    wrong = [k for k in expected.keys() & state.keys() if expected[k].shape != state[k].shape]
    if missing or extra or wrong:
        raise WeightFormatError(
            f"not a complete Krea 2 transformer: {len(missing)} missing, {len(extra)} unexpected, {len(wrong)} wrong "
            f"shape; examples {sorted([*missing, *extra, *wrong])[:5]}"
        )
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)


# The text settings of Qwen/Qwen3-VL-4B-Instruct. A single weight file does not contain them.
QWEN3_VL_4B_TEXT = {
    "vocab_size": 151936,
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-6,
    "rope_theta": 5_000_000,
    "rope_scaling": {"rope_type": "default", "mrope_interleaved": True, "mrope_section": [24, 20, 20]},
}


def load_text_model(file: Path, device="cuda", dtype=torch.bfloat16, text_config: dict | None = None):
    """Load the language model from one ComfyUI Qwen3-VL file, full precision or scaled FP8."""
    from safetensors.torch import load_file
    from transformers import Qwen3VLTextModel
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

    inspect_weights([file], allow_scaled_fp8=True)
    raw = load_file(file, device=str(device))
    if not any(key.startswith("model.visual.") for key in raw):
        raise WeightFormatError(f"{file.name} has no vision tensors, so it is a Qwen3 text model and not Qwen3-VL")
    text = {
        key.removeprefix("model.").removeprefix("language_model."): raw[key]
        for key in raw
        if key.startswith("model.") and not key.startswith("model.visual.")
    }
    config = Qwen3VLTextConfig(**(text_config or QWEN3_VL_4B_TEXT))
    with torch.device("meta"):
        model = Qwen3VLTextModel(config)
    model.load_state_dict(expand_scaled_fp8(text, dtype), strict=True, assign=True)
    # Rotary frequencies are not in the checkpoint. Casting the module to bfloat16 would round them.
    with torch.device(device):
        model.rotary_emb = type(model.rotary_emb)(config=config)
    return model


class TextEncoder:
    """Qwen3-VL-4B with Krea 2's template, padding layout and 12 hidden-state taps."""

    PREFIX = (
        "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
        "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

    def __init__(self, tokenizer, model):
        self.tokenizer, self.text_encoder = tokenizer, model
        self.text_encoder_select_layers = TAP_LAYERS
        self.prompt_template_encode_prefix = self.PREFIX
        self.prompt_template_encode_suffix = self.SUFFIX
        self.prompt_template_encode_start_idx = 34
        self.prompt_template_encode_num_suffix_tokens = 5
        lengths = [len(tokenizer(t).input_ids) for t in (self.PREFIX, self.SUFFIX)]
        if lengths != [34, 5]:
            raise ValueError(f"the tokenizer gives template lengths {lengths}; Krea 2 requires [34, 5]")

    @classmethod
    def load(cls, source: Path, tokenizer: Path, device="cuda", dtype=torch.bfloat16) -> TextEncoder:
        """Load a Hugging Face model folder or one ComfyUI file. Only the language model is used."""
        from transformers import AutoTokenizer, Qwen3VLModel

        if source.is_dir():
            model = Qwen3VLModel.from_pretrained(source, dtype=dtype).to(device)
        else:
            model = load_text_model(source, device, dtype)
        return cls(AutoTokenizer.from_pretrained(tokenizer), model.eval().requires_grad_(False))

    @torch.no_grad()
    def encode(self, prompts: Sequence[str]) -> TextConditioning:
        from diffusers import Krea2Pipeline

        # This diffusers method reads only the attributes set in __init__.
        embeds, mask = Krea2Pipeline.get_text_hidden_states(self, list(prompts), 512, self.text_encoder.device)
        return TextConditioning(embeds, mask)


class Decoder:
    def __init__(self, vae):
        self.vae = vae

    @classmethod
    def load(cls, source: Path, device="cuda", dtype=torch.bfloat16) -> Decoder:
        """Load a diffusers folder or one file with the original tensor names."""
        from diffusers import AutoencoderKLQwenImage
        from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
        from safetensors.torch import load_file

        if source.is_dir():
            vae = AutoencoderKLQwenImage.from_pretrained(source, torch_dtype=dtype)
        else:
            inspect_weights([source])
            vae = AutoencoderKLQwenImage()
            vae.load_state_dict(convert_wan_vae_to_diffusers(load_file(source)), strict=True)
            vae = vae.to(dtype)
        return cls(vae.to(device).eval().requires_grad_(False))

    @torch.no_grad()
    def decode(self, packed: torch.Tensor, config: SamplingConfig) -> list[Image.Image]:
        z = unpack_latents(packed, config).unsqueeze(2).to(self.vae.dtype)
        shape = (1, -1, 1, 1, 1)
        mean = torch.tensor(self.vae.config.latents_mean).view(shape).to(z)
        std = torch.tensor(self.vae.config.latents_std).view(shape).to(z)
        x = self.vae.decode(z * std + mean, return_dict=False)[0][:, :, 0]
        x = ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(image) for image in x]
