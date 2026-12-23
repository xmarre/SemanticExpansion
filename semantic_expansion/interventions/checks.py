"""Check the intervention tools on the loaded model, without images or a judge.

Every number is the root mean square change of the velocity in one transformer call at sigma 1. ``effect`` is the change
from the generic prompt to the named prompt. It gives the scale for all other values.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from semantic_expansion.backends import krea2 as k2
from semantic_expansion.interventions import design
from semantic_expansion.interventions.compile import denoise_with
from semantic_expansion.interventions.session import Session

EXACT = ("disabled_session", "after_session")
IMAGE = "image_replacement"


def depth_sites(blocks: int) -> list[str]:
    """Sites where a full-strength row swap can give different results, in execution order.

    The layerwise blocks, the projector and ``txt_in`` treat each token separately. A row swap at their output equals a
    swap at the last site before them.
    """
    picks = sorted({0, blocks // 4, blocks // 2, 3 * blocks // 4})
    return ["taps", "fusion.refiner.0", "text_in", *(f"block.{i:02d}.text" for i in picks)]


@torch.no_grad()
def run_checks(transformer, encode, rows_of, pair: design.Pair, config: k2.SamplingConfig, dtype, device, seed=0) -> dict:
    config = replace(config, steps=1, guidance=0.0)
    rows = {role: rows_of(pair.generic, pair.text(role)) for role in pair.prompt_ids}
    noise = k2.initial_noise([seed], config, dtype, device)
    sigma = noise.new_ones(1)

    def velocity(cond, model=transformer):
        return model(
            hidden_states=noise, encoder_hidden_states=cond.embeds, encoder_attention_mask=cond.mask, timestep=sigma,
            position_ids=k2.position_ids(cond.embeds.shape[1], config, device), return_dict=False,
        )[0].float()  # fmt: skip

    def swapped(site, donor, groups):
        record = design.state_record(pair, rows, site, "generic", donor, groups, claim="none", role="control")
        # One Euler step from sigma 1 to 0 gives latents = noise - velocity.
        out = denoise_with(record, transformer, encode, rows_of, [pair.generic], [seed], config, None, dtype, device)
        return out.float()

    def change(a, b):
        return float((a - b).square().mean().sqrt())

    generic, named = encode([pair.generic]), encode([pair.text("name")])
    plain, target = velocity(generic), velocity(named)
    with Session(transformer, generic) as session:
        disabled = velocity(generic, session)
    base_latents = k2.denoise(transformer, noise, config.sigmas(), config, generic).float()
    name_latents = k2.denoise(transformer, noise, config.sigmas(), config, named).float()
    result = {
        "effect": change(plain, target),
        "effect_latents": change(base_latents, name_latents),
        "disabled_session": change(disabled, plain),
    }
    category = slice(0, rows["generic"].n_category)
    result["encoder_category_rows"] = change(generic.embeds[:, category].float(), named.embeds[:, category].float())
    result["encoder_suffix_rows"] = change(generic.embeds[:, -5:].float(), named.embeds[:, -5:].float())
    order = torch.arange(rows["name"].text_len - 1, -1, -1, device=device)
    result["text_order_reversed"] = change(velocity(k2.TextConditioning(named.embeds[:, order], named.mask[:, order])), target)
    for site in depth_sites(len(transformer.transformer_blocks)):
        result[f"identity.{site}"] = change(swapped(site, "generic", ("category", "suffix")), base_latents)
        result[f"full_replacement.{site}"] = change(swapped(site, "name", ("all",)), name_latents)
    result["name_and_suffix.taps"] = change(swapped("taps", "name", ("name", "suffix")), name_latents)
    # After the last block only image rows reach the output, so donor image rows must give the donor's result.
    last = f"block.{len(transformer.transformer_blocks) - 1:02d}.image"
    result[IMAGE] = change(swapped(last, "name", ("all",)), name_latents)
    result["after_session"] = change(velocity(generic), plain)
    return result


def failures(result: dict, tolerance: float = 0.02, order_tolerance: float = 0.2) -> list[str]:
    """Return the failed checks.

    A disabled session must not change one bit. Other checks may show rounding, up to ``tolerance`` of the effect.
    Reversed text order adds numbers in another order in every block, so its rounding limit is ``order_tolerance``.
    ``full_replacement`` is not expected to hold after block 0, because image tokens have then already read the generic
    text.
    """
    failed = [key for key in EXACT if result[key] != 0]
    if not result["effect"] > 0:
        failed.append("effect")
    limits = {"text_order_reversed": "effect", "encoder_category_rows": "encoder_suffix_rows"}
    for key, value in result.items():
        early = key.startswith("full_replacement.") and ".block." not in key
        if key.startswith("identity.") or early or key in ("name_and_suffix.taps", IMAGE):
            limits[key] = "effect_latents"
        limit = order_tolerance if key == "text_order_reversed" else tolerance
        if key in limits and not value <= limit * result[limits[key]]:
            failed.append(key)
    return failed


def blocking(failed: list[str], sites: list[str]) -> list[str]:
    """Return the failed checks that make a run at ``sites`` meaningless: the tool itself, not a claim about the model."""
    needed = {*EXACT, "effect", *([IMAGE] if any(s.endswith(".image") for s in sites) else []), *(f"{kind}.{site}" for site in sites for kind in ("identity", "full_replacement"))}
    return [key for key in failed if key in needed]
