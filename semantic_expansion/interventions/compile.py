"""Turn an intervention record into edits for one batch and run it."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from contextlib import nullcontext

import torch

from semantic_expansion.backends import krea2 as k2
from semantic_expansion.interventions.amplify import References
from semantic_expansion.interventions.amplify import edit as amplify_edit
from semantic_expansion.interventions.application import Application
from semantic_expansion.interventions.attention import AttentionRecorder
from semantic_expansion.interventions.namespace import FORMS, AddedStates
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


def keep_latents(model, store: dict[int, torch.Tensor]):
    """Return a model for ``denoise`` that stores the latents at the start of each step."""
    last = None

    def call(**kwargs):
        nonlocal last
        time = float(kwargs["timestep"].flatten()[0])
        # A guided step calls the model twice at one noise level.
        if time != last:
            store[len(store)], last = kwargs["hidden_states"].detach().to("cpu", copy=True), time
        return model(**kwargs)

    return call


class LiveDonor:
    """Read a donor prompt on the latents of the recipient, once before each active step.

    The donor text rows then belong to the same image rows that the recipient has at this step.
    """

    def __init__(self, transformer, cond: k2.TextConditioning, site: str, steps: frozenset[int]):
        self.transformer, self.cond, self.site, self.steps = transformer, cond, site, steps
        self.states: dict = {}

    def attach(self, session: Session) -> Callable:
        """Return the model to pass to ``denoise``. It calls the donor and then ``session``."""
        cond, step = None, -1

        def call(**kwargs):
            nonlocal cond, step
            if session._branch(kwargs["encoder_hidden_states"]) == "cond":
                step += 1
                if step in self.steps:
                    latents = kwargs["hidden_states"]
                    if cond is None:
                        cond = self.cond.to(latents.device).expand(latents.shape[0])
                    with Session(self.transformer, cond, captures=[Capture(self.site)]) as donor:
                        donor(**{**kwargs, "encoder_hidden_states": cond.embeds, "encoder_attention_mask": cond.mask})
                    ((_, state),) = donor.states.items()
                    self.states = {(self.site, "cond", step): state}
            return session(**kwargs)

        return call


def compact_rows(state: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
    """Reduce name tokens to one token: their mean, with their mean length restored for each tap.

    ``state`` is ``(batch, tokens, ...)`` and the result ``(batch, 1, ...)``.
    """
    return _mean_with_length(state[:, list(rows)].float())


def _mean_with_length(parts: torch.Tensor) -> torch.Tensor:
    """Average axis 1. Averaging different directions shortens a vector, so the mean length of the parts is restored."""
    mean = parts.mean(1, keepdim=True)
    length = parts.norm(dim=-1, keepdim=True).mean(1, keepdim=True)
    return mean * length / mean.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _donor_rows(p, transformer, encode, rows_of: RowsOf, site, steps, config, uncond, dtype, device) -> torch.Tensor:
    """Read the added rows of each donor text and join them."""
    parts = []
    for text in p["donor_texts"]:
        donor = rows_of(p["donor_context"], text)
        states = donor_states(transformer, encode, [text], [0], site, steps, config, uncond, dtype, device)
        (state,) = states.values()
        # The first token of the addition is its comma.
        rows = donor.rows("name")
        parts.append(state[:, rows] if p["donor_form"] == "tokens" else compact_rows(state, rows[1:]).to(state.dtype))
    added = torch.cat(parts, dim=1)
    if p["donor_form"] == "mean":
        added = _mean_with_length(added.float()).to(added.dtype)
    return added


def _added_rows(
    record, transformer, encode, rows_of: RowsOf, seeds, config, uncond, dtype, device, name_states: AddedStates | None
) -> StateEdit:
    """Append name states from other prompts to the recipient. Its own rows stay unchanged.

    ``donor_form`` is ``tokens`` (every token of the addition), ``compact`` (one token per donor) or ``mean`` (one token
    for all donors together). The forms of ``namespace`` take their rows from ``name_states``.
    """
    p, site = record["parameters"], record["site"]["name"]
    if Site.parse(site).seed_dependent:
        raise ValueError("added rows need a site before the first transformer block")
    steps, recipient = active_steps(p, config.steps), rows_of(p["generic_text"], p["recipient_text"])
    if recipient.n_name:
        raise ValueError("added rows need the generic prompt as recipient")
    if p["donor_form"] in FORMS:
        if name_states is None or site != "taps":
            raise ValueError(f"donor form {p['donor_form']!r} needs a name space and the site taps")
        added = name_states(p, seeds).to(device, dtype)
    else:
        added = _donor_rows(p, transformer, encode, rows_of, site, steps, config, uncond, dtype, device)
    extended = PromptRows(p["recipient_text"], recipient.n_category, added.shape[1], recipient.text_len)
    index = extended.rows("name")

    def change(state: torch.Tensor, _context) -> torch.Tensor:
        state = state.clone()
        state[:, index] = added.to(state)
        return state

    return StateEdit(site, change, extended.mask()[None].expand(len(seeds), -1).to(device), steps)


def _state_edit(
    record, transformer, encode, rows_of: RowsOf, seeds, config, uncond, dtype, device, watch: list[Application] | None = None,
    live: list[LiveDonor] | None = None,
) -> StateEdit:  # fmt: skip
    """Build the edit. ``watch`` receives a monitor for a change with one donor, ``live`` a donor to attach."""
    p, site = record["parameters"], record["site"]["name"]
    steps, groups, texts = active_steps(p, config.steps), tuple(p["groups"]), p["donor_texts"]
    donor_seeds = [s + p["donor_seed_offset"] for s in seeds]
    recipient = rows_of(p["generic_text"], p["recipient_text"])
    context, reads = p.get("donor_context") or p["generic_text"], p.get("donor_image", "own")
    if context != p["generic_text"] and groups != ("name",):
        raise ValueError("a donor with another context can give only its name tokens")
    if reads not in ("own", "recipient"):
        raise ValueError(f"unknown donor_image {reads!r}")
    if reads == "recipient" and (live is None or p["donor_draw"] != "single" or p["donor_seed_offset"] or not Site.parse(site).seed_dependent):
        raise ValueError("a donor on the recipient's image needs one donor text, the same seed and a site after block 0")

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
    elif p["donor_draw"] == "listed":
        # Each seed has its own donor text, which need not contain the generic words.
        chosen = [texts[s - p["first_listed_seed"]] for s in seeds]
        if min(seeds) < p["first_listed_seed"]:
            raise ValueError(f"no donor text is listed for seed {min(seeds)}")
        plans = [plan_rows(recipient, rows_of(t, t), groups) for t in chosen]
        states = run(chosen)
    elif p["donor_draw"] in ("single", "per_sample"):
        if p["donor_draw"] == "single" and len(texts) != 1:
            raise ValueError("a single donor needs exactly one donor text")
        chosen = [texts[donor_index(p["semantic_seed"], s, len(texts))] for s in seeds]
        plans = [plan_rows(recipient, rows_of(context, t), groups, p.get("into"), p.get("name_tokens")) for t in chosen]
        if reads == "recipient":
            live.append(LiveDonor(transformer, encode([texts[0]]), site, steps))
        else:
            states = run(chosen)
    else:
        raise ValueError(f"unknown donor_draw {p['donor_draw']!r}")
    if Site.parse(site).stream == "image":
        if groups != ("all",) or (p["mode"], p["strength"]) != ("donor", 1.0):
            raise ValueError("image rows support only a full replacement by the donor")
        lookup = donor_lookup(states, site)
        return _watched(StateEdit(site, lambda state, context: lookup(context).to(state), None, steps), None, watch)

    def donor(context) -> torch.Tensor:
        return donor_lookup(live[-1].states if reads == "recipient" else states, site)(context)

    plan = stack_plans(plans)
    writer = row_writer(
        plan, donor, mode=p["mode"], strength=p["strength"], seed=p["value_seed"], taps=p["taps"],
        sample_seeds=seeds if p["donor_draw"] == "listed" else None,
    )  # fmt: skip
    changes_mask = not torch.equal(plan.mask, recipient.mask().expand_as(plan.mask))
    edit = StateEdit(site, writer, plan.mask.to(device) if changes_mask else None, steps)
    # The monitor compares one set of rows, so it needs a donor whose rows go to the same places in every image.
    if p["donor_draw"] == "listed":
        return _watched(edit, (plan.select & plan.mask).any(0), watch)
    if p["donor_draw"] != "single":
        return edit
    return _watched(edit, plan.select[0] & plan.mask[0], watch)


def _watched(edit: StateEdit, rows: torch.Tensor | None, watch: list[Application] | None) -> StateEdit:
    if watch is None:
        return edit
    watch.append(Application(edit, rows))
    return watch[-1].edit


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
    config: k2.SamplingConfig, uncond: k2.TextConditioning | None, dtype, device, name_states: AddedStates | None = None,
    references: References | None = None, application: list[dict] | None = None,
    recorder: AttentionRecorder | None = None, latents_at: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:  # fmt: skip
    """Sample latents under one intervention. All samples use the recipient text of the record.

    ``application`` receives one record per image that shows that the change reached the model. ``recorder``
    measures the attention of the changed run. ``latents_at`` receives the latents at the start of each step.
    """
    p = record["parameters"]
    if set(texts) != {p["recipient_text"]}:
        raise ValueError(f"{record['intervention_id']} applies only to {p['recipient_text']!r}")
    if p["branch"] != "cond":
        raise ValueError("only the conditional branch is supported")
    edits, cuts, watch, live = [], [], [], []
    if record["kind"] == "attention_edit":
        cuts = [_cut(record, rows_of, config)]
    elif record["kind"] == "state_swap":
        shared = (record, transformer, encode, rows_of, seeds, config, uncond, dtype, device)
        edits = [_added_rows(*shared, name_states) if p.get("donor_form") else _state_edit(*shared, None if application is None else watch, live)]
        if (until := p.get("until_block")) is not None:
            # From the next block on, the text mask is that of the recipient again, so added rows are out of reach.
            if Site.parse(record["site"]["name"]).order >= 100 + until or edits[0].mask is None:
                raise ValueError(f"no rows added before block {until} can be closed after it")
            mask = rows_of(p["generic_text"], p["recipient_text"]).mask()[None].expand(len(seeds), -1).to(device)
            edits.append(StateEdit(f"block.{until:02d}.text", None, mask, edits[0].steps))
    elif record["kind"] == "activation_addition":
        if references is None:
            raise ValueError("amplification needs reference states")
        edits = [amplify_edit(p, record["site"]["name"], references, seeds, active_steps(p, config.steps))]
    else:
        raise ValueError(f"unsupported kind {record['kind']!r}")
    cond = encode(texts)
    guided = uncond if config.guidance else None
    noise = k2.initial_noise(seeds, config, dtype, device)
    with Session(transformer, cond, guided, edits=edits, cuts=cuts) as session:
        handles = [w.listen(session) for w in watch]
        try:
            model = live[0].attach(session) if live else session
            if latents_at is not None:
                model = keep_latents(model, latents_at)
            with recorder.attached(session) if recorder else nullcontext():
                latents = k2.denoise(model, noise, config.sigmas(), config, cond, guided)
        finally:
            for handle in filter(None, handles):
                handle.remove()
    for w in watch:
        application += w.report(seeds)
    return latents
