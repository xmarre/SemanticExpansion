"""Apply one LoRA file to a Krea 2 transformer for a part of the denoising steps.

The adapter runs beside the base layers through forward hooks. The base weights never change, so the model is exactly
the unchanged one when the adapter is off.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import torch

# F16/krea2-turbo-sda, revision cb18dce26a4db307b7e4cf1cce3192e4de0d6160, diffusers file.
KNOWN = {"50002747327d3e315f34233df9b5a779bdee487bc06c4a3cdb7129d291046053": "F16/krea2-turbo-sda v1.0"}


class Lora:
    def __init__(self, name: str, sha256: str, pairs: dict, transformer: torch.nn.Module, strength: float = 1.0):
        """``pairs`` maps a module name to ``(down, up, scale)``."""
        self.record = {"name": name, "sha256": sha256, "strength": strength}
        modules = dict(transformer.named_modules())
        self.targets = []
        for module_name, (down, up, scale) in pairs.items():
            module = modules.get(module_name)
            if not isinstance(module, torch.nn.Linear):
                raise ValueError(f"the adapter changes {module_name}, which is not a linear layer of this model")
            if (down.shape[1], up.shape[0]) != (module.in_features, module.out_features) or down.shape[0] != up.shape[1]:
                raise ValueError(f"{module_name}: adapter shapes {tuple(down.shape)}, {tuple(up.shape)} do not fit")
            weight = module.weight
            self.targets.append((module, down.to(weight), up.to(weight), scale * strength))

    @classmethod
    def load(cls, file: Path, transformer: torch.nn.Module, known: dict[str, str] = KNOWN) -> Lora:
        from safetensors.torch import load_file

        from semantic_expansion.backends.krea2 import sha256_file

        digest = sha256_file(file)
        if digest not in known:
            raise ValueError(f"{file.name} is not a known adapter (SHA-256 {digest})")
        return cls(known[digest], digest, read_pairs(load_file(file)), transformer)

    @contextlib.contextmanager
    def active(self):
        def hook(down, up, scale):
            return lambda module, args, output: output + scale * (args[0] @ down.T @ up.T)

        handles = [m.register_forward_hook(hook(d, u, s)) for m, d, u, s in self.targets]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()


def read_pairs(state: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Read keys in the diffusers format. Every tensor must be used, so a partly understood file is an error."""
    state = {k.removeprefix("transformer."): v for k, v in state.items()}
    pairs = {}
    for key in [k for k in state if k.endswith(".lora_A.weight")]:
        name = key.removesuffix(".lora_A.weight")
        down, up, alpha = state.pop(key), state.pop(f"{name}.lora_B.weight"), state.pop(f"{name}.alpha", None)
        # Without a stored alpha, alpha equals the rank.
        pairs[name] = (down, up, 1.0 if alpha is None else float(alpha) / down.shape[0])
    if state or not pairs:
        raise ValueError(f"unexpected adapter tensors: {sorted(state)[:5]}")
    return pairs
