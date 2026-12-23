"""Turn an intervention record into edits for one batch and run it."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence

import torch

from semantic_expansion.backends import krea2 as k2
from semantic_expansion.interventions.rows import GROUPS, PromptRows, plan_rows, stack_plans
from semantic_expansion.interventions.session import AttentionCut, Capture, Session, Site, StateEdit, donor_lookup
from semantic_expansion.interventions.values import row_writer

# Read the rows of a prompt text: rows_of(generic, text).
RowsOf = Callable[[str, str], PromptRows]


def donor_index(semantic_seed: int, sample_seed: int, count: int) -> int:
    """Draw a donor for one image. The draw depends on both seeds and not on batching or the diffusion noise."""
    digest = hashlib.sha256(f"{semantic_seed}/{sample_seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % count


def active_steps(parameters: dict, total: int) -> frozenset[int]:
    first, last = parameters["first_step"], parameters["last_step"]
    last = total - 1 if last is None else last
    if not 0 <= first <= last < total:
        raise ValueError(f"steps {first}..{last} are outside a schedule of {total} steps")
    return frozenset(range(first, last + 1))


def donor_states(
    transformer, encode, texts, seeds, site: str, steps: frozenset[int], config: k2.SamplingConfig, uncond, dtype, device
) -> dict:
    """Run the donor prompts and keep their states. A seed-independent site needs only one transformer call."""
    cond, sigmas = encode(texts), config.sigmas()
    if Site.parse(site).seed_dependent:
        sigmas, kept = sigmas[: max(steps) + 2], steps
    else:
        config, sigmas, kept = k2.SamplingConfig(1, 0.0, config.mu, config.width, config.height), sigmas[:2], frozenset({0})
    noise = k2.initial_noise(seeds, config, dtype, device)
    guided = uncond if config.guidance else None
    with Session(transformer, cond, guided, captures=[Capture(site, kept)]) as session:
        k2.denoise(session, noise, sigmas, config, cond, guided)
    return session.states


def _state_edit(record, transformer, encode, rows_of: RowsOf, seeds, config, uncond, dtype, device) -> StateEdit:
    p, site = record["parameters"], record["site"]["name"]
    steps, groups, texts = active_steps(p, config.steps), tuple(p["groups"]), p["donor_texts"]
    donor_seeds = [s + p["donor_seed_offset"] for s in seeds]
    recipient = rows_of(p["generic_text"], p["recipient_text"])

    def run(donor_batch: Sequence[str]) -> dict:
        return donor_states(transformer, encode, donor_batch, donor_seeds, site, steps, config, uncond, dtype, device)

    if p["donor_draw"] == "mean":
        donors = [rows_of(p["generic_text"], t) for t in texts]
        if not set(groups) <= set(GROUPS) or ("name" in groups and len({d.n_name for d in donors}) > 1):
            raise ValueError("a mean needs donors with equal token counts in every selected group")
        plans = [plan_rows(recipient, donors[0], groups)] * len(seeds)
        total: dict = {}
        for text in texts:
            for key, state in run([text] * len(seeds)).items():
                total[key] = total.get(key, 0) + state.float() / len(texts)
        states = {key: value.to(dtype) for key, value in total.items()}
    elif p["donor_draw"] in ("single", "per_sample"):
        if p["donor_draw"] == "single" and len(texts) != 1:
            raise ValueError("a single donor needs exactly one donor text")
        chosen = [texts[donor_index(p["semantic_seed"], s, len(texts))] for s in seeds]
        plans = [plan_rows(recipient, rows_of(p["generic_text"], t), groups) for t in chosen]
        states = run(chosen)
    else:
        raise ValueError(f"unknown donor_draw {p['donor_draw']!r}")
    plan = stack_plans(plans)
    writer = row_writer(
        plan, donor_lookup(states, site), mode=p["mode"], strength=p["strength"], seed=p["value_seed"], taps=p["taps"]
    )
    changes_mask = not torch.equal(plan.mask, recipient.mask().expand_as(plan.mask))
    return StateEdit(site, writer, plan.mask.to(device) if changes_mask else None, steps)


def _cut(record, rows_of: RowsOf, config) -> AttentionCut:
    p = record["parameters"]
    keys: str | torch.Tensor = "image"
    if p["keys"] != "image":
        rows = rows_of(p["generic_text"], p["recipient_text"])
        keys = torch.zeros(1, rows.text_len, dtype=torch.bool)
        keys[0, rows.rows(p["keys"])] = True
        if not keys.any():
            raise ValueError(f"{p['recipient_text']!r} has no {p['keys']} tokens")
    return AttentionCut(tuple(record["site"]["layers"]), p["queries"], keys, active_steps(p, config.steps))


@torch.no_grad()
def denoise_with(
    record: dict, transformer, encode, rows_of: RowsOf, texts: Sequence[str], seeds: Sequence[int],
    config: k2.SamplingConfig, uncond: k2.TextConditioning | None, dtype, device,
) -> torch.Tensor:  # fmt: skip
    """Sample latents under one intervention. All samples use the recipient text of the record."""
    p = record["parameters"]
    if set(texts) != {p["recipient_text"]}:
        raise ValueError(f"{record['intervention_id']} applies only to {p['recipient_text']!r}")
    if p["branch"] != "cond":
        raise ValueError("only the conditional branch is supported")
    edits, cuts = [], []
    if record["kind"] == "attention_edit":
        cuts = [_cut(record, rows_of, config)]
    elif record["kind"] == "state_swap":
        edits = [_state_edit(record, transformer, encode, rows_of, seeds, config, uncond, dtype, device)]
    else:
        raise ValueError(f"unsupported kind {record['kind']!r}")
    cond = encode(texts)
    guided = uncond if config.guidance else None
    noise = k2.initial_noise(seeds, config, dtype, device)
    with Session(transformer, cond, guided, edits=edits, cuts=cuts) as session:
        return k2.denoise(session, noise, config.sigmas(), config, cond, guided)
