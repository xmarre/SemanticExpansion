"""SigLIP 2 So400m/14 at 384 px, loaded from the official big_vision checkpoint.

The checkpoint and the tokenizer are public files, so no model hub is needed:

* https://storage.googleapis.com/big_vision/siglip2/siglip2_so400m14_384.npz
* https://storage.googleapis.com/big_vision/gemma_tokenizer.model
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CHECKPOINT_SHA256 = "279e4db401fa4ac771c30396c288f8d8b33451cfbc31186096d7078226c1dffa"
TOKENIZER_SHA256 = "6969e64047744a44bb3abfb5c50f8de0f7ed8b571d5444426ef931f651d1a0ef"

IMAGE_SIZE = 384
PATCH = 14
TEXT_LEN = 64
EOS_ID = 1
PAD_ID = 0
EPS = 1e-6


class _Block(torch.nn.Module):
    def __init__(self, dim: int, mlp: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln0 = torch.nn.LayerNorm(dim, eps=EPS)
        self.qkv = torch.nn.Linear(dim, 3 * dim)
        self.out = torch.nn.Linear(dim, dim)
        self.ln1 = torch.nn.LayerNorm(dim, eps=EPS)
        self.fc0 = torch.nn.Linear(dim, mlp)
        self.fc1 = torch.nn.Linear(mlp, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln0(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.fc1(F.gelu(self.fc0(self.ln1(x)), approximate="tanh"))


class _Pool(torch.nn.Module):
    """Attention pooling with one learned query, then a residual MLP."""

    def __init__(self, dim: int, mlp: int, heads: int):
        super().__init__()
        self.heads = heads
        self.probe = torch.nn.Parameter(torch.empty(1, 1, dim))
        self.q = torch.nn.Linear(dim, dim)
        self.kv = torch.nn.Linear(dim, 2 * dim)
        self.out = torch.nn.Linear(dim, dim)
        self.ln = torch.nn.LayerNorm(dim, eps=EPS)
        self.fc0 = torch.nn.Linear(dim, mlp)
        self.fc1 = torch.nn.Linear(mlp, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.heads
        q = self.q(self.probe.expand(b, -1, -1)).view(b, 1, h, d // h).transpose(1, 2)
        k, v = self.kv(x).view(b, n, 2, h, d // h).permute(2, 0, 3, 1, 4)
        y = self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, 1, d))
        return (y + self.fc1(F.gelu(self.fc0(self.ln(y)), approximate="tanh")))[:, 0]


class Siglip2(torch.nn.Module):
    def __init__(self, dim: int = 1152, mlp: int = 4304, heads: int = 16, depth: int = 27, vocab: int = 256000):
        super().__init__()
        self.patch = torch.nn.Conv2d(3, dim, PATCH, PATCH)
        self.img_pos = torch.nn.Parameter(torch.empty(1, (IMAGE_SIZE // PATCH) ** 2, dim))
        self.img_blocks = torch.nn.ModuleList(_Block(dim, mlp, heads) for _ in range(depth))
        self.img_norm = torch.nn.LayerNorm(dim, eps=EPS)
        self.pool = _Pool(dim, mlp, heads)
        self.embed = torch.nn.Embedding(vocab, dim)
        self.txt_pos = torch.nn.Parameter(torch.empty(1, TEXT_LEN, dim))
        self.txt_blocks = torch.nn.ModuleList(_Block(dim, mlp, heads) for _ in range(depth))
        self.txt_norm = torch.nn.LayerNorm(dim, eps=EPS)
        self.txt_head = torch.nn.Linear(dim, dim)
        self.logit_scale = 1.0
        self.logit_bias = 0.0

    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        """``[B, 3, 384, 384]`` in [-1, 1] to unit vectors ``[B, 1152]``."""
        x = self.patch(pixels).flatten(2).transpose(1, 2) + self.img_pos
        for block in self.img_blocks:
            x = block(x)
        return F.normalize(self.pool(self.img_norm(x)).float(), dim=-1)

    def encode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """``[B, 64]`` token ids to unit vectors ``[B, 1152]``. The last position is the pooled one."""
        x = self.embed(tokens) + self.txt_pos
        for block in self.txt_blocks:
            x = block(x)
        return F.normalize(self.txt_head(self.txt_norm(x)[:, -1]).float(), dim=-1)

    def logits(self, image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """Pairwise sigmoid logits ``[images, texts]``."""
        return image @ text.T * self.logit_scale + self.logit_bias


def _convert(npz, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Map checkpoint arrays to module names. Casts on read, so that two full copies never coexist."""

    def t(name):
        return torch.from_numpy(npz["params/" + name]).to(dtype)

    def linear(prefix, outs, inputs=1):
        """Flax kernel ``[in..., out...]`` to torch weights. With several names, axis 0 is the layer."""
        w, b = t(prefix + "/kernel"), t(prefix + "/bias")
        if isinstance(outs, str):
            outs, w, b = [outs], w[None], b[None]
        n_in = math.prod(w.shape[1 : 1 + inputs])
        for out, wi, bi in zip(outs, w, b, strict=True):
            state[out + ".weight"] = wi.reshape(n_in, -1).T.clone()
            state[out + ".bias"] = bi.reshape(-1).clone()

    def norm(prefix, outs):
        w, b = t(prefix + "/scale"), t(prefix + "/bias")
        if isinstance(outs, str):
            outs, w, b = [outs], w[None], b[None]
        for out, wi, bi in zip(outs, w, b, strict=True):
            state[out + ".weight"], state[out + ".bias"] = wi.clone(), bi.clone()

    def merge(out, parts):
        for kind in ("weight", "bias"):
            state[f"{out}.{kind}"] = torch.cat([state.pop(f"{p}.{kind}") for p in parts])

    def tower(prefix, out, depth=27):
        layers = [f"{out}.{i}." for i in range(depth)]
        att = prefix + "/encoderblock/MultiHeadDotProductAttention_0/"
        for name in ("query", "key", "value"):
            linear(att + name, [o + name for o in layers])
        for o in layers:
            merge(o + "qkv", [o + "query", o + "key", o + "value"])
        linear(att + "out", [o + "out" for o in layers], inputs=2)
        for j in (0, 1):
            norm(f"{prefix}/encoderblock/LayerNorm_{j}", [o + f"ln{j}" for o in layers])
            linear(f"{prefix}/encoderblock/MlpBlock_0/Dense_{j}", [o + f"fc{j}" for o in layers])

    state: dict[str, torch.Tensor] = {}
    state["patch.weight"] = t("img/embedding/kernel").permute(3, 2, 0, 1)
    state["patch.bias"] = t("img/embedding/bias")
    state["img_pos"] = t("img/pos_embedding")
    tower("img/Transformer", "img_blocks")
    norm("img/Transformer/encoder_norm", "img_norm")
    head = "img/MAPHead_0/"
    state["pool.probe"] = t(head + "probe")
    att = head + "MultiHeadDotProductAttention_0/"
    linear(att + "query", "pool.q")
    linear(att + "key", "pool.key")
    linear(att + "value", "pool.value")
    merge("pool.kv", ["pool.key", "pool.value"])
    linear(att + "out", "pool.out", inputs=2)
    norm(head + "LayerNorm_0", "pool.ln")
    for j in (0, 1):
        linear(head + f"MlpBlock_0/Dense_{j}", f"pool.fc{j}")
    state["embed.weight"] = t("txt/Embed_0/embedding")
    state["txt_pos"] = t("txt/pos_embedding")
    tower("txt/Encoder_0", "txt_blocks")
    norm("txt/Encoder_0/encoder_norm", "txt_norm")
    linear("txt/head", "txt_head")
    return state


def load_model(checkpoint: str | Path, device: str = "cpu", dtype: torch.dtype = torch.float32) -> Siglip2:
    with torch.device("meta"):
        model = Siglip2()
    with np.load(checkpoint) as npz:
        model.load_state_dict({k: v.contiguous() for k, v in _convert(npz, dtype).items()}, assign=True)
        model.logit_scale = float(np.exp(npz["params/t"][0]))
        model.logit_bias = float(npz["params/b"][0])
    return model.to(device).eval().requires_grad_(False)


class Tokenizer:
    def __init__(self, path: str | Path):
        import sentencepiece

        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(path))

    def __call__(self, texts: Sequence[str]) -> torch.Tensor:
        rows = []
        for text in texts:
            ids = self.sp.encode(text.lower())[: TEXT_LEN - 1] + [EOS_ID]
            rows.append(ids + [PAD_ID] * (TEXT_LEN - len(ids)))
        return torch.tensor(rows)


def preprocess(image: Image.Image) -> torch.Tensor:
    """Resize to a square without crop, as in the official evaluation, and scale to [-1, 1]."""
    image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 127.5 - 1


def embed_texts(model: Siglip2, tokenizer: Tokenizer, texts: Sequence[str], batch: int = 32) -> torch.Tensor:
    device = model.img_pos.device
    with torch.inference_mode():
        return torch.cat([model.encode_tokens(t.to(device)).cpu() for t in tokenizer(texts).split(batch)])


def embed_images(model: Siglip2, images: Iterable[Image.Image], batch: int = 8) -> torch.Tensor:
    weight = model.img_pos
    out, pending = [], []

    def flush():
        with torch.inference_mode():
            out.append(model.encode_image(torch.stack(pending).to(weight.device, weight.dtype)).cpu())
        pending.clear()

    for image in images:
        pending.append(preprocess(image))
        if len(pending) == batch:
            flush()
    if pending:
        flush()
    return torch.cat(out)
