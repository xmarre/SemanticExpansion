"""Build intervention records for one generic prompt and one accessible concept.

The donor and control prompts all have the form ``<generic>, <addition>``. Taking token groups from a donor gives a
factorial design: no group is the generic run, every group is the donor run, one group alone tests sufficiency, and
the donor run without one group tests necessity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from semantic_expansion import records
from semantic_expansion.interventions import amplify, namespace
from semantic_expansion.interventions.rows import NAME_FIRST_SEPARATOR, PromptRows
from semantic_expansion.interventions.session import Site

OTHER_SEED_OFFSET = 1_000_000


@dataclass(frozen=True)
class Pair:
    """``unrelated`` and ``filler`` replace the concept name in control donors.

    ``unrelated`` names something outside the category. ``filler`` names no listed concept. Both need the token count
    of ``name``, so that a control differs from the treatment only in content.
    """

    pair_id: str
    generic: str
    name: str
    unrelated: str
    filler: str

    def text(self, role: str) -> str:
        if role == "name_first":
            return f"{self.name}{NAME_FIRST_SEPARATOR}{self.generic}"
        return self.generic if role == "generic" else f"{self.generic}, {getattr(self, role)}"

    @property
    def prompt_ids(self) -> dict[str, str]:
        roles = ("generic", "name", "unrelated", "filler", "name_first")
        return {role: f"{self.pair_id}.{role.replace('_', '-')}" for role in roles}


def check_token_counts(pair: Pair, rows: Mapping[str, PromptRows]) -> None:
    counts = {role: rows[role].n_name for role in ("name", "unrelated", "filler")}
    if len(set(counts.values())) != 1:
        raise records.RecordError(f"{pair.pair_id}: the additions need equal token counts, got {counts}")


def separable_groups(site: Site) -> tuple[str, ...]:
    """Before the first refiner block no text token has read a later token, so ``category`` cannot carry the name."""
    return ("name", "suffix") if site.order < 30 else ("category", "name", "suffix")


def held_fixed(recipient: PromptRows, donor: PromptRows | None, **overrides: str) -> dict:
    same = "matched" if donor is None or donor.count == recipient.count else "differs"
    words = "matched" if donor is None or donor.text == recipient.text else "differs"
    base = {
        "token_count": same,
        "attention_mask": same,
        "token_positions": same,
        "layer_stack": "matched",
        "context_words": words,
        "model_state": "matched",
    }
    return {**base, **overrides}


def state_record(
    pair: Pair,
    rows: Mapping[str, PromptRows],
    site: str,
    recipient: str,
    donor: str,
    groups: Sequence[str],
    *,
    claim: str,
    role: str = "treatment",
    mode: str = "donor",
    strength: float = 1.0,
    seed: int = 0,
    donor_seed_offset: int = 0,
    taps: Sequence[int] | None = None,
    first_step: int = 0,
    last_step: int | None = None,
    controls: Sequence[dict] = (),
) -> dict:
    parsed = Site.parse(site)
    if parsed.stream != "text" and tuple(groups) != ("all",):
        raise ValueError("token groups exist only at text sites")
    if donor_seed_offset and not parsed.seed_dependent:
        raise ValueError(f"{site} does not depend on the seed, so a donor seed has no effect")
    variant = [recipient, "from", donor.replace("_", "-"), *groups]
    variant += [mode] if mode != "donor" else []
    variant += [f"a{strength:g}"] if strength != 1.0 else []
    variant += ["otherseed"] if donor_seed_offset else []
    variant += ["taps" + "-".join(map(str, taps))] if taps is not None else []
    variant += [f"steps{first_step}-{'end' if last_step is None else last_step}"] if first_step or last_step is not None else []
    overrides = {}
    if mode == "tap_permuted" or taps is not None:
        overrides["layer_stack"] = "differs"
    if donor_seed_offset:
        overrides["model_state"] = "differs"
    if donor == "name_first" and "name" not in groups and tuple(groups) != ("all",):
        # The edit keeps the recipient's tokens. The donor states come from later positions of the encoder.
        overrides |= {"token_count": "matched", "attention_mask": "matched", "token_positions": "differs"}
    if parsed.stream == "image":
        # The recipient keeps its own text. Only image rows, which every run has, come from the donor.
        overrides |= dict.fromkeys(("token_count", "attention_mask", "token_positions"), "matched")
    last = "last" if last_step is None else last_step
    record = {
        "schema_version": "1.0",
        "intervention_id": f"{pair.pair_id}.{site}.{'-'.join(variant)}",
        "kind": "state_swap",
        "site": {
            "name": site,
            "tensor": "(batch, tokens, taps, dim)" if parsed.has_taps else "(batch, tokens, dim)",
            "layers": [parsed.order % 10] if parsed.order < 100 else [parsed.order - 100],
            "tokens": "all image" if parsed.stream == "image" else "+".join(groups),
            "steps": f"{first_step}..{last}",
        },
        "role": role,
        "claim": claim if role == "treatment" else "none",
        "randomness": {"type": "deterministic"},
        "donor_prompt_id": pair.prompt_ids[donor],
        "recipient_prompt_id": pair.prompt_ids[recipient],
        "controls": list(controls),
        "held_fixed": held_fixed(rows[recipient], rows[donor], **overrides),
        "parameters": {
            "generic_text": pair.generic,
            "recipient_text": pair.text(recipient),
            "donor_texts": [pair.text(donor)],
            "donor_draw": "single",
            "donor_seed_offset": donor_seed_offset,
            "semantic_seed": 0,
            "groups": list(groups),
            "mode": mode,
            "strength": strength,
            "value_seed": seed,
            "taps": None if taps is None else list(taps),
            "first_step": first_step,
            "last_step": last_step,
            "branch": "cond",
        },
    }
    return records.validate("intervention", record, record["intervention_id"])


def _link(kind: str, record: dict) -> dict:
    return {"control_type": kind, "intervention_id": record["intervention_id"]}


def factorial(pair: Pair, rows: Mapping[str, PromptRows], site: str) -> list[dict]:
    """Return the sufficiency and necessity arms of one site with their controls."""
    check_token_counts(pair, rows)
    parsed, groups = Site.parse(site), separable_groups(Site.parse(site))

    def make(recipient, donor, chosen, **fields):
        return state_record(pair, rows, site, recipient, donor, chosen, **fields)

    identity = make("generic", "generic", ("category", "suffix"), claim="none", role="control")
    full = make("generic", "name", ("all",), claim="none", role="control")
    result = [identity, full]
    for group in groups:
        # Sufficiency: one group from the named donor enters the generic run.
        controls = [
            ("unrelated_donor", make("generic", "unrelated", (group,), claim="none", role="control")),
            ("generic_paraphrase_donor", make("generic", "filler", (group,), claim="none", role="control")),
            ("norm_matched_random", make("generic", "name", (group,), claim="none", role="control", mode="random")),
        ]
        if parsed.has_taps:
            permuted = make("generic", "name", (group,), claim="none", role="control", mode="tap_permuted")
            controls.append(("layer_order_permuted", permuted))
        result += [record for _, record in controls]
        links = [_link("identity_swap", identity), _link("full_state_replacement", full)]
        links += [_link(kind, record) for kind, record in controls]
        result.append(make("generic", "name", (group,), claim="sufficiency", controls=links))
        # Necessity: the group is replaced in the named run by a group with the same token count.
        random = make("name", "filler", (group,), claim="none", role="control", mode="random")
        result.append(random)
        links = [_link("norm_matched_random", random)]
        result.append(make("name", "filler", (group,), claim="necessity", controls=links))
    if parsed.seed_dependent:
        # The donor is another seed of the same prompt, so no name enters. Labels come from the judge afterwards.
        chosen = ("category", "suffix")
        links = [_link("identity_swap", identity)]
        result.append(
            make("generic", "generic", chosen, claim="sufficiency", donor_seed_offset=OTHER_SEED_OFFSET, controls=links)
        )
        other = make("generic", "name", ("all",), claim="none", role="control", donor_seed_offset=OTHER_SEED_OFFSET)
        result.append(other)
    return result


def category_screen(pair: Pair, rows: Mapping[str, PromptRows], site: str) -> list[dict]:
    """Rewrite existing rows of the generic run with states that have read the name. The token count stays constant.

    The donor prompt puts the name first, so its category tokens can carry the name. The arms rewrite the category
    tokens alone, or together with the suffix tokens. The random control changes the category tokens by equal lengths.
    """

    def make(groups, **fields):
        return state_record(pair, rows, site, "generic", "name_first", groups, **fields)

    random = make(("category",), claim="none", role="control", mode="random")
    links = [_link("norm_matched_random", random)]
    return [
        random,
        make(("category",), claim="sufficiency", controls=links),
        make(("category", "suffix"), claim="sufficiency", controls=links),
    ]


def place_records(pair: Pair, rows: Mapping[str, PromptRows], places: Sequence[Mapping]) -> list[dict]:
    """Put rows of the named run into the generic run at each place, with the same diffusion seed.

    ``groups`` of a place selects text tokens. Without it, every row is replaced. With ``donor_context`` the donor reads
    the name after that context instead of the generic words. With ``donor_image`` = ``recipient`` it reads the name on
    the image rows of the generic run and not on those of its own run. ``strength`` and ``mode`` are those of
    ``row_writer``. ``into`` writes the name tokens over the tokens of a group of the generic prompt. ``name_tokens`` keeps
    only the last tokens of the name. ``until_block`` closes the text mask of added rows after that block.

    The arms differ only in the place, so each one is a control for the others.
    """

    def make(place, **fields):
        steps = {key: place[key] for key in ("first_step", "last_step")}
        fields |= {key: place[key] for key in ("mode", "strength") if key in place}
        record = state_record(pair, rows, place["site"], "generic", "name", tuple(place.get("groups", ("all",))), **steps, **fields)
        if place.get("into"):
            record["intervention_id"] += f"-into-{place['into']}"
            record["parameters"]["into"] = place["into"]
            record["held_fixed"] |= {"token_count": "matched", "attention_mask": "matched"}
        for key, label in (("name_tokens", "last"), ("until_block", "until")):
            if key in place:
                record["intervention_id"] += f"-{label}{place[key]}"
                record["parameters"][key] = place[key]
        context, image = place.get("donor_context"), place.get("donor_image", "own")
        if context:
            record["intervention_id"] += "-othercontext"
            record["donor_prompt_id"] = None
            record["parameters"] |= {"donor_context": context, "donor_texts": [f"{context}, {pair.name}"]}
        if image != "own":
            record["intervention_id"] += f"-{image}image"
            record["parameters"]["donor_image"] = image
        return record

    links = [{**_link("other", make(p, claim="none", role="control")), "note": "The same donor at another place"} for p in places]
    result = []
    for i, place in enumerate(places):
        record = make(place, claim="sufficiency", controls=links[:i] + links[i + 1 :])
        record["parameters"]["donor_concept_ids"] = [pair.pair_id]
        result.append(records.validate("intervention", record, record["intervention_id"]))
    return result


def composition_records(group_id: str, generic: str, plan: Mapping, rows_of) -> dict[str, dict]:
    """Replace the text of the first steps by another text for each seed. Later steps read the unchanged generic text.

    ``scenes`` uses texts without the category. ``random`` changes the same rows by equal lengths in random directions.
    ``plants`` uses named plants and is a reference. ``rows_of(generic, text)`` reads the tokens of a text.
    """
    texts, site = plan["early_texts"], plan["site"]
    if Site.parse(site).seed_dependent or not len(set(texts["scenes"])) == len(set(texts["plants"])) == len(texts["scenes"]):
        raise ValueError("early texts need a site before block 0 and one distinct text for each seed")
    expected = rows_of(generic, generic).count
    if wrong := [t for t in texts["scenes"] if rows_of(t, t).count != expected]:
        raise records.RecordError(f"these scene texts do not have the token count of {generic!r}: {wrong}")
    ids = {arm: f"{group_id}.{site}.early-{arm}" for arm in ("scenes", "random", "plants")}
    result = {}
    for arm, record_id in ids.items():
        matched = "differs" if arm == "plants" else "matched"
        record = {
            "schema_version": "1.0",
            "intervention_id": record_id,
            "kind": "state_swap",
            "site": {
                "name": site, "tensor": "(batch, tokens, taps, dim)" if Site.parse(site).has_taps else "(batch, tokens, dim)",
                "layers": [Site.parse(site).order % 10], "tokens": "all" if arm == "plants" else "category+suffix",
                "steps": f"{plan['first_step']}..{plan['last_step']}",
            },
            "role": "treatment" if arm == "scenes" else "control",
            "claim": "mechanism_performance" if arm == "scenes" else "none",
            "randomness": {"type": "deterministic"} if arm != "random" else {
                "type": "stochastic", "distribution": "one random direction per image, token and tap, independent of the diffusion noise",
                "scope": "per_sample",
            },
            "donor_prompt_id": None,
            "recipient_prompt_id": f"{group_id}.generic",
            "controls": [] if arm != "scenes" else [
                {"control_type": "norm_matched_random", "intervention_id": ids["random"]},
                {"control_type": "other", "intervention_id": ids["plants"], "note": "Early texts that name plants outside the list"},
            ],
            "held_fixed": {
                "token_count": matched, "attention_mask": matched, "token_positions": matched,
                "layer_stack": "matched", "context_words": "differs", "model_state": "matched",
            },
            "parameters": {
                "generic_text": generic, "recipient_text": generic, "form": arm,
                "donor_texts": list(texts["plants" if arm == "plants" else plan["random_matches"]]),
                "donor_draw": "listed", "first_listed_seed": plan["first_seed"], "donor_seed_offset": 0,
                "groups": ["all"] if arm == "plants" else ["category", "suffix"],
                "mode": "random" if arm == "random" else "donor", "strength": 1.0, "value_seed": plan["semantic_seed"],
                "semantic_seed": plan["semantic_seed"], "taps": None,
                "first_step": plan["first_step"], "last_step": plan["last_step"], "branch": "cond",
            },
        }  # fmt: skip
        result[arm] = records.validate("intervention", record, record_id)
    return result


def added_id(group_id: str, site: str, form: str) -> str:
    return f"{group_id}.{site}.added-{form}"


def added_record(
    group_id: str, generic: str, context: str, names: Mapping[str, str], form: str, site: str, controls: Mapping[str, str]
) -> dict:
    """Append states of the ``names`` (concept id to name) to the generic run. The donors read them after ``context``.

    ``controls`` maps the id of each comparison arm to a note.
    """
    if form not in ("tokens", "compact", "mean"):
        raise ValueError(f"unknown donor form {form!r}")
    if Site.parse(site).seed_dependent or not names or (form == "mean" and len(names) < 2):
        raise ValueError("added rows need a site before block 0 and one name, or at least two for a mean")
    count = {"tokens": "all name tokens", "compact": "one token per name", "mean": "one token for all names"}[form]
    record = {
        "schema_version": "1.0",
        "intervention_id": added_id(group_id, site, form),
        "kind": "state_swap",
        "site": {
            "name": site,
            "tensor": "(batch, tokens, taps, dim)" if Site.parse(site).has_taps else "(batch, tokens, dim)",
            "layers": [Site.parse(site).order % 10],
            "tokens": f"added: {count}",
            "steps": "0..last",
        },
        "role": "treatment",
        "claim": "sufficiency",
        "randomness": {"type": "deterministic"},
        "donor_prompt_id": None,
        "recipient_prompt_id": f"{group_id}.generic",
        "controls": [{"control_type": "other", "intervention_id": i, "note": note} for i, note in controls.items()],
        "held_fixed": {
            "token_count": "differs", "attention_mask": "differs", "token_positions": "differs",
            "layer_stack": "matched", "context_words": "differs", "model_state": "matched",
        },
        "parameters": {
            "generic_text": generic, "recipient_text": generic, "donor_context": context,
            "donor_texts": [f"{context}, {name}" for name in names.values()], "donor_concept_ids": list(names),
            "donor_form": form, "first_step": 0, "last_step": None, "branch": "cond",
        },
    }  # fmt: skip
    return records.validate("intervention", record, record["intervention_id"])


def space_record(group_id: str, generic: str, plan: Mapping, form: str, concept: str | None, controls: Mapping[str, str]) -> dict:
    """Append name states that come from a set of other names. ``form`` is one of ``namespace.FORMS``.

    ``name`` keeps the states of the target. ``span`` replaces them by their projection on the states of the fitted
    plants, which do not include the target. The sampled forms draw new states for each image, and ``mean-plants`` adds
    one fixed state. These forms have no target.
    """
    if form not in namespace.FORMS or (form in namespace.UNNAMED) != (concept is None):
        raise ValueError(f"donor form {form!r} does not fit concept {concept!r}")
    if plan["site"] != "taps":
        raise ValueError("name states are defined at taps")
    names = {concept: plan["names"][concept]} if concept else {}
    record = added_record(group_id, generic, plan["context"], names or {"none": "none"}, "tokens", "taps", controls)
    record["intervention_id"] = added_id(group_id, "taps", form)
    sampled = f"added: {plan['sampled_tokens']} constructed tokens"
    record["site"]["tokens"] = {
        "name": "added: all tokens of the bare name", "span": "added: all tokens of the bare name, projected",
    }.get(form, sampled)  # fmt: skip
    record["parameters"] |= {"donor_form": form, "fit": plan["fit"] if form != "name" else None}
    if form in namespace.UNNAMED:
        record["claim"] = "mechanism_performance"
        record["parameters"] |= {
            "donor_texts": [], "donor_concept_ids": [], "sampled_tokens": plan["sampled_tokens"], "semantic_seed": plan["semantic_seed"],
        }  # fmt: skip
    if form.startswith("sampled"):
        covariance = "random directions of the same length" if form == "sampled-random" else "their covariance"
        names = "unrelated names" if form == "sampled-other" else "fitted plant names"
        record["randomness"] = {
            "type": "stochastic",
            "distribution": f"mean of the {names} plus a deviation with {covariance}, independent of the diffusion noise",
            "scope": "per_sample",
        }
    return records.validate("intervention", record, record["intervention_id"])


def amplify_id(group_id: str, site: str, form: str, gain: float) -> str:
    return f"{group_id}.{site}.{form}-x{gain:g}"


def amplify_record(group_id: str, generic: str, plan: Mapping, site: str, form: str, gain: float) -> dict:
    """Move the text states of each image away from the mean over reference seeds, or by equal length at random."""
    if form not in amplify.FORMS or not Site.parse(site).seed_dependent or Site.parse(site).stream != "text" or gain <= 1:
        raise ValueError(f"amplification needs a text site after block 0, a known form and a gain above 1: {site} {form} {gain}")
    other = next(f for f in amplify.FORMS if f != form)
    note = "Equal length for each token at the first active step, random direction" if form == "amplified" else "The direction of the image's own deviation"
    first, last = plan["first_step"], plan["last_step"]
    record = {
        "schema_version": "1.0",
        "intervention_id": amplify_id(group_id, site, form, gain),
        "kind": "activation_addition",
        "site": {
            "name": site, "tensor": "(batch, tokens, dim)", "layers": [Site.parse(site).order - 100],
            "tokens": "all text", "steps": f"{first}..{last}",
        },
        "role": "treatment" if form == "amplified" else "control",
        "claim": "mechanism_performance" if form == "amplified" else "none",
        "randomness": {"type": "deterministic"} if form == "amplified" else {
            "type": "stochastic", "distribution": "one random direction per token, independent of the diffusion noise", "scope": "per_sample",
        },
        "donor_prompt_id": None,
        "recipient_prompt_id": f"{group_id}.generic",
        "controls": [{"control_type": "other", "intervention_id": amplify_id(group_id, site, other, gain), "note": note}],
        "held_fixed": {
            "token_count": "matched", "attention_mask": "matched", "token_positions": "matched",
            "layer_stack": "matched", "context_words": "matched", "model_state": "matched",
        },
        "parameters": {
            "generic_text": generic, "recipient_text": generic, "form": form, "gain": gain, "first_step": first, "last_step": last,
            "first_reference_seed": plan["first_reference_seed"], "reference_seeds": plan["reference_seeds"],
            "semantic_seed": plan["semantic_seed"], "branch": "cond",
        },
    }  # fmt: skip
    return records.validate("intervention", record, record["intervention_id"])


def mixture(
    pair: Pair, rows: Mapping[str, PromptRows], site: str, names: Sequence[str], semantic_seed: int = 0
) -> list[dict]:
    """Compare a random donor per image with the mean of the same donors, both at the suffix.

    Every donor has the same suffix length, so names with different token counts can be combined. The mean arm is
    deterministic. If it widens coverage as much as the random arm, per-image randomness is not needed.
    """
    if len(names) < 2:
        raise ValueError("a mixture needs at least two names")
    base = state_record(pair, rows, site, "generic", "name", ("suffix",), claim="mechanism_performance")
    texts = [f"{pair.generic}, {name}" for name in names]
    result = []
    for draw in ("mean", "per_sample"):
        record = {**base, "parameters": {**base["parameters"], "donor_texts": texts, "donor_draw": draw}}
        record["parameters"]["semantic_seed"] = semantic_seed
        record["intervention_id"] = f"{pair.pair_id}.{site}.suffix-mixture-{draw.replace('_', '-')}"
        record["donor_prompt_id"] = None
        record["held_fixed"] = {**base["held_fixed"], "token_positions": "differs"}
        if draw == "per_sample":
            record["randomness"] = {
                "type": "stochastic",
                "distribution": f"uniform over {len(names)} donor texts, independent of the diffusion noise",
                "scope": "per_sample",
            }
        result.append(records.validate("intervention", record, record["intervention_id"]))
    return result


def cut_record(
    pair: Pair, recipient: str, queries: str, keys: str, blocks: Sequence[int], *, first_step: int = 0, last_step: int | None = None
) -> dict:
    """Return a record that blocks attention from ``queries`` to ``keys``. ``keys`` is a token group or ``image``."""
    blocks = sorted(blocks)
    span = f"b{blocks[0]:02d}-{blocks[-1]:02d}" if len(blocks) > 1 else f"b{blocks[0]:02d}"
    steps = f"{first_step}-{'end' if last_step is None else last_step}"
    record = {
        "schema_version": "1.0",
        "intervention_id": f"{pair.pair_id}.cut.{recipient}-{queries}-not-{keys}-{span}-steps{steps}",
        "kind": "attention_edit",
        "site": {
            "name": "block.attention",
            "tensor": "(batch, 1, queries, keys) boolean attention mask",
            "layers": blocks,
            "tokens": f"queries: {queries}; removed keys: {keys}",
            "steps": f"{first_step}..{'last' if last_step is None else last_step}",
        },
        "role": "treatment",
        "claim": "necessity",
        "randomness": {"type": "deterministic"},
        "donor_prompt_id": None,
        "recipient_prompt_id": pair.prompt_ids[recipient],
        "controls": [],
        "held_fixed": {
            "token_count": "matched", "attention_mask": "differs", "token_positions": "matched",
            "layer_stack": "not_applicable", "context_words": "matched", "model_state": "matched",
        },
        "parameters": {
            "generic_text": pair.generic, "recipient_text": pair.text(recipient), "queries": queries, "keys": keys,
            "first_step": first_step, "last_step": last_step, "branch": "cond",
        },
    }  # fmt: skip
    return record


def cuts(pair: Pair, blocks: int = 28) -> list[dict]:
    """Return the attention arms of one pair.

    The first arm keeps the text rows of the generic run independent of the image. If the mix of concepts stays the
    same, the choice between concepts does not need the text rows to change with the seed.
    """
    everything = range(blocks)
    arms = [
        (
            cut_record(pair, "generic", "text", "image", everything),
            cut_record(pair, "generic", "text", "suffix", everything),
            "Another cut on the same queries. It removes fewer edges, so compare image quality as well",
        ),
        (
            cut_record(pair, "name", "image", "name", everything),
            cut_record(pair, "filler", "image", "name", everything),
            "The same edges are removed where the addition names no concept",
        ),
        (
            cut_record(pair, "name", "image", "suffix", everything),
            cut_record(pair, "filler", "image", "suffix", everything),
            "The same edges are removed where the addition names no concept",
        ),
    ]
    result = []
    for treatment, control, note in arms:
        control = {**control, "role": "control", "claim": "none"}
        treatment = {**treatment, "controls": [{**_link("other", control), "note": note}]}
        result += [records.validate("intervention", r, r["intervention_id"]) for r in (control, treatment)]
    return result
