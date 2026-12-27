"""Check on the real weights that a loss on the slot states trains the module and nothing else.

The frozen encoder computes in bfloat16, where a finite difference is mostly rounding noise. The derivative is therefore
compared with finite differences on a float32 copy of the same weights, and the bfloat16 gradient with the float32 one.
"""

from __future__ import annotations

import hashlib
import time

import torch

from semantic_expansion.slots.objective import assign, cosine_cost


def digest(module: torch.nn.Module) -> str:
    """Hash of all parameters and buffers of a frozen module, without the parameters of the slot module inside it."""
    hasher = hashlib.sha256()
    values = {k.replace(".base.", "."): v for k, v in [*module.named_parameters(), *module.named_buffers()]}
    for name, value in sorted(values.items()):
        if not name.endswith((".down", ".up")):
            hasher.update(name.encode())
            hasher.update(value.detach().contiguous().cpu().flatten().view(torch.uint8).numpy())
    return hasher.hexdigest()


# Relative to the length of the parameters. Slot inputs are strongly curved, so their slope shows only in small steps.
STEPS = (1e-2, 1e-3, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7)


def groups(module: torch.nn.Module) -> dict[str, list[torch.nn.Parameter]]:
    found: dict[str, list[torch.nn.Parameter]] = {"inputs": [], "adapter_up": [], "adapter_down": []}
    for name, p in module.named_parameters():
        if p.requires_grad:
            found["adapter_" + name.rsplit(".", 1)[1] if name.startswith("adapters.") else "inputs"].append(p)
    return {k: v for k, v in found.items() if v}


def norm(values: list[torch.Tensor | None]) -> float:
    return float(torch.stack([v.detach().float().square().sum() for v in values if v is not None] or [torch.zeros(())]).sum().sqrt())


def fixed_loss(trainer, wording: str, prompt, targets, seeds, chosen) -> torch.Tensor:
    """The training loss with a fixed assignment, so that it is smooth in the parameters."""
    states = trainer.slots(wording, prompt, seeds, targets.shape[1])
    return cosine_cost(states, targets).gather(1, chosen[:, None]).mean()


def compare_precisions(trainer, precise, wording: str, prompt, targets, seeds) -> dict:
    """``precise`` is a trainer on float32 weights with the same module state."""
    with torch.no_grad():
        chosen = assign(cosine_cost(precise.slots(wording, prompt, seeds, targets.shape[1]), targets))
    out, gradients = {}, {}
    for name, t in (("bfloat16", trainer), ("float32", precise)):
        t.module.zero_grad(set_to_none=True)
        loss = fixed_loss(t, wording, prompt, targets, seeds, chosen)
        loss.backward()
        out[f"loss_{name}"] = float(loss.detach())
        gradients[name] = {k: [p.grad.detach().clone() for p in v] for k, v in groups(t.module).items()}
    out["groups"] = {}
    for key, parameters in groups(precise.module).items():
        exact, rounded = gradients["float32"][key], gradients["bfloat16"][key]
        length = norm(exact)
        dot = float(sum((a.double() * b.double()).sum() for a, b in zip(exact, rounded)))
        row = {"norm": length, "cosine_bfloat16_float32": dot / max(length * norm(rounded), 1e-30), "parameter_norm": norm(parameters), "finite_difference": {}}
        scale = norm(parameters)
        for relative in STEPS:
            size, values = relative * scale, []
            for sign in (1, -1):
                with torch.no_grad():
                    saved = [p.clone() for p in parameters]
                    for p, g in zip(parameters, exact):
                        p += sign * size * g / max(length, 1e-30)
                    values.append(float(fixed_loss(precise, wording, prompt, targets, seeds, chosen).double()))
                    for p, s in zip(parameters, saved):
                        p.copy_(s)
            row["finite_difference"][str(relative)] = (values[0] - values[1]) / (2 * size) / max(length, 1e-30)
        out["groups"][key] = row
    trainer.module.zero_grad(set_to_none=True)
    return out


def failures(result: dict) -> list[str]:
    """Rules fixed before the run."""
    found = []
    for step in result["steps"]:
        if not step["finite"]:
            found.append(f"step {step['step']}: a gradient is not finite")
        if step["gradient"]["inputs"] == 0:
            found.append(f"step {step['step']}: the slot inputs get no gradient")
    last = result["steps"][-1]["gradient"]
    found += [f"{k} gets no gradient after the first update" for k, v in last.items() if v == 0]
    if result["frozen_gradients"]:
        found.append(f"{result['frozen_gradients']} frozen tensors have a gradient")
    if result["frozen_before"] != result["frozen_after"]:
        found.append("frozen weights changed")
    for key, row in result["precision"]["groups"].items():
        errors = [abs(v - 1) for v in row["finite_difference"].values()]
        # Two neighboring step sizes must agree, so that no single size can pass by chance.
        if min(max(pair) for pair in zip(errors, errors[1:])) > 0.05:
            found.append(f"{key}: finite differences disagree with the gradient by more than 5%")
        if row["cosine_bfloat16_float32"] < 0.8:
            found.append(f"{key}: the bfloat16 gradient points elsewhere than the float32 gradient")
    if result["real_names_found"] < 0.95:
        found.append("real name vectors in the slots do not give the states of the names")
    return found


class Clock:
    """Time and peak memory of a part of the work."""

    def __init__(self, device: torch.device):
        self.cuda = device.type == "cuda"
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.started = time.monotonic()

    def read(self) -> dict:
        if self.cuda:
            torch.cuda.synchronize()
            return {"seconds": time.monotonic() - self.started, "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                    "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}  # fmt: skip
        return {"seconds": time.monotonic() - self.started}
