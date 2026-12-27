"""Check the objective and the decision rule on synthetic hierarchies, on a CPU.

The output shows how the method behaves when the answer is known. It is not evidence about Krea 2 or Qwen3-VL.

Two worlds have equal geometry. In ``shared``, the differences between members recur in many categories, so unseen
categories can be predicted. In ``private``, every category has its own differences, so nothing can be predicted.
"""

from __future__ import annotations

import argparse
import json

import torch

from semantic_expansion.slots.evaluate import Bank, Limits, read, summarize, verdict
from semantic_expansion.slots.objective import assignment_loss, random_pair_loss

DIM, CODE, NAMES = 96, 12, 16


def world(kind: str, seed: int, train: int = 40, test: int = 24):
    g = torch.Generator().manual_seed(seed)
    unit = lambda *shape: torch.nn.functional.normalize(torch.randn(*shape, generator=g), dim=-1)  # noqa: E731
    codes = torch.randn(train + test, CODE, generator=g) @ torch.randn(CODE, DIM, generator=g)
    codes = torch.nn.functional.normalize(codes, dim=-1)
    pool = unit(20, DIM)
    members = []
    for _ in range(train + test):
        kinds = pool[torch.randperm(len(pool), generator=g)[:NAMES]] if kind == "shared" else unit(NAMES, DIM)
        members.append(kinds + 0.1 * unit(NAMES, DIM))
    states = codes[:, None] + torch.stack(members)
    return codes, states[:, :, None], train


class Generator(torch.nn.Module):
    def __init__(self, noise: int = 16, width: int = 256, flow: bool = False):
        super().__init__()
        self.noise, self.flow = (DIM if flow else noise), flow
        size = DIM + self.noise + flow
        self.net = torch.nn.Sequential(
            torch.nn.Linear(size, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(),
            torch.nn.Linear(width, DIM),
        )  # fmt: skip

    def sample(self, prompt: torch.Tensor, z: torch.Tensor, steps: int = 20) -> torch.Tensor:
        prompt = prompt.expand(len(z), -1)
        if not self.flow:
            return self.net(torch.cat([prompt, z], -1))[:, None]
        for i in range(steps):
            z = z + self.net(torch.cat([prompt, z, torch.full((len(z), 1), i / steps)], -1)) / steps
        return z[:, None]


def fit(objective: str, codes, states, train: int, seed: int, steps: int) -> Generator:
    torch.manual_seed(seed)
    model, g = Generator(flow=objective == "flow"), torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(steps):
        loss = 0.0
        for c in torch.randint(train, (8,), generator=g).tolist():
            z = torch.randn(2 * NAMES, model.noise, generator=g)
            if objective == "flow":
                z = torch.randn(256, model.noise, generator=g)
                x = states[c, torch.randint(NAMES, (len(z),), generator=g), 0]
                t = torch.rand(len(z), 1, generator=g)
                v = model.net(torch.cat([codes[c].expand(len(z), -1), (1 - t) * z + t * x, t], -1))
                loss = loss + (v - (x - z)).square().mean() / 8
            else:
                out = model.sample(codes[c], z)
                part = assignment_loss(out, states[c]) if objective == "assignment" else random_pair_loss(out, states[c], g)
                loss = loss + part / 8
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


@torch.no_grad()
def test(sample, codes, states, chosen: range, shift: int = 0, seeds: int = 64) -> dict:
    """``sample`` maps a prompt code and a seed generator to states. ``shift`` conditions on another category."""
    bank = Bank(states.flatten(0, 1), tuple(f"{c}/{i}" for c in range(len(states)) for i in range(NAMES)),
                tuple(str(c) for c in range(len(states)) for _ in range(NAMES)))  # fmt: skip
    out = {}
    for k, c in enumerate(chosen):
        prompt = codes[chosen[(k + shift) % len(chosen)]]
        slots = sample(prompt, torch.Generator().manual_seed(1000 + c), seeds)
        out[str(c)] = summarize(read(slots, bank, torch.zeros(1, DIM)), str(c), Limits())
    return out


def samplers(codes, states, train: int, seed: int, steps: int) -> dict:
    known = states[:train, :, 0]
    residuals = (known - codes[:train, None]).flatten(0, 1)

    def dictionary(prompt, g, n):
        c = int((codes[:train] @ prompt).argmax())
        return known[c, torch.randint(NAMES, (n,), generator=g)][:, None]

    def moved(prompt, g, n):
        return (prompt + residuals[torch.randint(len(residuals), (n,), generator=g)])[:, None]

    def gaussian(prompt, g, n):
        weights = torch.randn(n, len(residuals), generator=g) / len(residuals) ** 0.5
        return (prompt + residuals.mean(0) + weights @ (residuals - residuals.mean(0)))[:, None]

    def learned(model):
        return lambda prompt, g, n: model.sample(prompt, torch.randn(n, model.noise, generator=g))

    found = {"dictionary": dictionary, "moved residual": moved, "gaussian": gaussian}
    for objective in ("random pairs", "assignment", "flow"):
        found[objective] = learned(fit(objective, codes, states, train, seed, steps))
    return found


def run(kind: str, seed: int, steps: int = 3000, categories: int = 40) -> dict:
    codes, states, train = world(kind, seed, categories)
    unseen = range(train, len(codes))
    rows, arms = {}, samplers(codes, states, train, seed, steps)
    usual = test(arms["gaussian"], codes, states, unseen)
    for name, sample in arms.items():
        seen = test(sample, codes, states, range(min(train, 12)))
        rows[name] = {
            "seen_hit_rate": sum(s["hit_rate"] for s in seen.values()) / len(seen),
            "seen_names": sum(s["names"] for s in seen.values()) / len(seen),
            "seen_on_category": sum(s["on_category"] for s in seen.values()) / len(seen),
            **verdict(test(sample, codes, states, unseen), test(sample, codes, states, unseen, shift=1), usual),
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", choices=("shared", "private"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--categories", type=int, default=40, help="training categories; few of them can be stored as a list")
    args = parser.parse_args()
    print(json.dumps({"world": args.world, "seed": args.seed, "steps": args.steps, "categories": args.categories,
                      "arms": run(args.world, args.seed, args.steps, args.categories)}, indent=1))


if __name__ == "__main__":
    main()
