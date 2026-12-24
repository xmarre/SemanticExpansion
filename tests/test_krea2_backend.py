"""Contract tests on a tiny randomly initialised transformer. They do not measure Krea 2 output quality."""

import math

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from semantic_expansion.backends import krea2 as k2

TINY = dict(
    in_channels=64, num_layers=2, attention_head_dim=16, num_attention_heads=2, num_key_value_heads=1,
    intermediate_size=32, timestep_embed_dim=16, text_hidden_dim=8, num_text_layers=3, text_num_attention_heads=2,
    text_num_key_value_heads=2, text_intermediate_size=16, axes_dims_rope=(4, 6, 6),
)  # fmt: skip


@pytest.fixture
def transformer():
    from diffusers import Krea2Transformer2DModel

    torch.manual_seed(0)
    return Krea2Transformer2DModel(**TINY).eval()


def conditioning(seed, valid, batch=1):
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(batch, 10, dtype=torch.bool)
    mask[:, :valid] = True
    return k2.TextConditioning(torch.randn(batch, 10, 3, 8, generator=g), mask)


def pipeline(transformer, distilled):
    from diffusers import FlowMatchEulerDiscreteScheduler, Krea2Pipeline

    scheduler = FlowMatchEulerDiscreteScheduler(
        use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15, base_image_seq_len=256, max_image_seq_len=6400
    )
    return Krea2Pipeline(scheduler, None, None, None, transformer, is_distilled=distilled)


def test_native_settings():
    raw, turbo = k2.NATIVE_CONFIGS["raw"], k2.NATIVE_CONFIGS["turbo"]
    assert (raw.steps, raw.guidance, raw.standard_cfg_scale) == (52, 3.5, 4.5)
    assert raw.resolved_mu == pytest.approx(0.90625)
    assert (turbo.steps, turbo.guidance, turbo.resolved_mu) == (8, 0.0, 1.15)


@pytest.mark.parametrize("variant", ["raw", "turbo"])
def test_sigmas_match_official_formula(variant):
    config = k2.NATIVE_CONFIGS[variant]
    t = np.linspace(1, 0, config.steps + 1)[:-1]
    e = math.exp(config.resolved_mu)
    expected = [*(e / (e + (1 / t - 1))), 0.0]
    np.testing.assert_allclose(config.sigmas().numpy(), expected, atol=1e-6)


@pytest.mark.parametrize(("distilled", "guidance", "mu"), [(False, 3.5, None), (True, 0.0, 1.15)])
def test_loop_matches_diffusers_pipeline(transformer, distilled, guidance, mu):
    config = k2.SamplingConfig(steps=6, guidance=guidance, mu=mu, width=64, height=96)
    cond, uncond = conditioning(1, 7, 2), conditioning(2, 4, 2)
    noise = k2.initial_noise([3, 4], config, torch.float32, "cpu")
    pipe = pipeline(transformer, distilled)
    pipe.set_progress_bar_config(disable=True)
    negative = {"negative_prompt_embeds": uncond.embeds, "negative_prompt_embeds_mask": uncond.mask}
    expected = pipe(
        prompt_embeds=cond.embeds, prompt_embeds_mask=cond.mask, height=96, width=64, num_inference_steps=6,
        guidance_scale=guidance, latents=noise, output_type="latent", **(negative if guidance else {}),
    ).images  # fmt: skip
    actual = k2.denoise(transformer, noise, config.sigmas(), config, cond, uncond if guidance else None)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_split_schedule_reproduces_full_run_at_existing_sigma(transformer):
    config = k2.SamplingConfig(steps=6, guidance=0.0, mu=1.15, width=64, height=64)
    sigmas, cond = config.sigmas(), conditioning(1, 7)
    noise = k2.initial_noise([5], config, torch.float32, "cpu")
    first, second = k2.split_sigmas(sigmas, float(sigmas[2]))
    assert len(first) == 3 and len(second) == 5
    middle = k2.denoise(transformer, noise, first, config, cond)
    torch.testing.assert_close(
        k2.denoise(transformer, middle, second, config, cond), k2.denoise(transformer, noise, sigmas, config, cond)
    )


def test_split_rejects_endpoints():
    with pytest.raises(ValueError):
        k2.split_sigmas(k2.NATIVE_CONFIGS["raw"].sigmas(), 1.0)


def test_masked_text_tokens_do_not_affect_output(transformer):
    config = k2.SamplingConfig(steps=2, guidance=0.0, mu=1.15, width=64, height=64)
    noise = k2.initial_noise([5], config, torch.float32, "cpu")
    cond = conditioning(1, 7)
    changed = cond.embeds.clone()
    changed[:, 7:] = 100.0
    a = k2.denoise(transformer, noise, config.sigmas(), config, cond)
    b = k2.denoise(transformer, noise, config.sigmas(), config, k2.TextConditioning(changed, cond.mask))
    torch.testing.assert_close(a, b)


def test_noise_depends_on_seed_and_not_on_batch():
    config = k2.SamplingConfig(steps=1, guidance=0.0, mu=1.15, width=64, height=64)
    pair = k2.initial_noise([7, 8], config, torch.float32, "cpu")
    assert torch.equal(pair[1:], k2.initial_noise([8], config, torch.float32, "cpu"))
    assert not torch.equal(pair[0], pair[1])
    assert k2.unpack_latents(pair, config).shape == (2, 16, 8, 8)
    assert torch.equal(k2.pack_latents(k2.unpack_latents(pair, config)), pair)


def test_guidance_requires_unconditional_text(transformer):
    config = k2.SamplingConfig(steps=1, guidance=1.0, mu=1.15, width=64, height=64)
    noise = k2.initial_noise([1], config, torch.float32, "cpu")
    with pytest.raises(ValueError, match="unconditional"):
        k2.denoise(transformer, noise, config.sigmas(), config, conditioning(1, 7))


def test_load_transformer_round_trip_and_rejection(transformer, tmp_path):
    good = tmp_path / "good.safetensors"
    state = {k: v.contiguous() for k, v in transformer.state_dict().items()}
    save_file(state, good)
    loaded = k2.load_transformer(good, device="cpu", dtype=torch.float32, model_config=TINY)
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in state.items())

    partial = tmp_path / "partial.safetensors"
    save_file(dict(list(state.items())[1:]), partial)
    with pytest.raises(k2.WeightFormatError, match="1 missing"):
        k2.load_transformer(partial, device="cpu", dtype=torch.float32, model_config=TINY)

    for name, tensor in {"img_in.scale_weight": torch.ones(1), "x.weight": torch.ones(2, dtype=torch.int8)}.items():
        bad = tmp_path / "bad.safetensors"
        save_file({**state, name: tensor}, bad)
        with pytest.raises(k2.WeightFormatError):
            k2.inspect_weights([bad])


def test_text_encoder_taps_follow_layer_outputs_with_padding_inside_the_template():
    from transformers import Qwen3VLConfig, Qwen3VLModel

    text = dict(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=36, num_attention_heads=2,
                num_key_value_heads=1, head_dim=8, rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]})  # fmt: skip
    vision = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=16, deepstack_visual_indexes=[0])
    torch.manual_seed(0)
    model = Qwen3VLModel(Qwen3VLConfig(text_config=text, vision_config=vision)).eval()

    class Tokenizer:
        def __call__(self, text, truncation=False, padding=None, max_length=None, return_tensors=None):
            from transformers import BatchFeature

            if isinstance(text, str):
                return BatchFeature({"input_ids": [1] * (34 if text == k2.TextEncoder.PREFIX else 5)})
            rows = [[2] * 5 if t == k2.TextEncoder.SUFFIX else [1] * 34 + [ord(c) % 60 for c in t[len(k2.TextEncoder.PREFIX):]] for t in text]
            width = max_length or max(map(len, rows))
            mask = [[1] * len(r) + [0] * (width - len(r)) for r in rows]
            ids = [r + [0] * (width - len(r)) for r in rows]
            return BatchFeature({"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)})

    encoder = k2.TextEncoder(Tokenizer(), model)
    outputs = {}
    hooks = [layer.register_forward_hook(lambda m, a, o, i=i: outputs.__setitem__(i, o[0] if isinstance(o, tuple) else o))
             for i, layer in enumerate(model.language_model.layers)]  # fmt: skip
    text_cond = encoder.encode(["palm"])
    for hook in hooks:
        hook.remove()
    assert text_cond.embeds.shape == (1, 512, 12, 16)
    assert text_cond.mask[0].nonzero().flatten().tolist() == [0, 1, 2, 3, *range(507, 512)]
    for slot, tap in enumerate(k2.TAP_LAYERS):
        torch.testing.assert_close(text_cond.embeds[:, :, slot], outputs[tap - 1][:, 34:])

    # Padding must not change valid tokens: compare with an unpadded sequence of 34 + 4 + 5 tokens.
    ids = torch.tensor([[1] * 34 + [ord(c) % 60 for c in "palm"] + [2] * 5])
    plain = model(input_ids=ids, output_hidden_states=True).hidden_states
    expected = torch.stack([plain[i] for i in k2.TAP_LAYERS], dim=2)[0, 34:]
    torch.testing.assert_close(text_cond.embeds[0][text_cond.mask[0]], expected, rtol=1e-3, atol=1e-4)


@torch.no_grad()
def test_continuation_inside_the_encoder():
    from transformers import DynamicCache, Qwen3VLTextModel
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

    settings = {**k2.QWEN3_VL_4B_TEXT, "vocab_size": 64, "hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 2,
                "num_key_value_heads": 1, "head_dim": 8,
                "rope_scaling": {"rope_type": "default", "mrope_interleaved": True, "mrope_section": [2, 1, 1]}}  # fmt: skip
    torch.manual_seed(0)
    model = Qwen3VLTextModel(Qwen3VLTextConfig(**settings)).eval()
    prompt = torch.arange(1, 8)[None]

    def taps(output):
        return torch.stack([output.hidden_states[i] for i in k2.TAP_LAYERS], dim=2)

    # Choose three tokens one after another with the tied embedding as output matrix, and keep their states.
    generator, cache = torch.Generator().manual_seed(1), DynamicCache()
    output = model(input_ids=prompt, past_key_values=cache, use_cache=True, output_hidden_states=True)
    ids, states = [], []
    for _ in range(3):
        logits = output.last_hidden_state[:, -1] @ model.embed_tokens.weight.T
        ids.append(torch.multinomial(logits.softmax(-1), 1, generator=generator))
        output = model(input_ids=ids[-1], past_key_values=cache, use_cache=True, output_hidden_states=True)
        states.append(taps(output))
    # The states are those of the text itself, so this is a prompt expansion that never prints its words.
    encoded = taps(model(input_ids=torch.cat([prompt, *ids], 1), output_hidden_states=True))
    torch.testing.assert_close(torch.cat(states, 1), encoded[:, 7:], rtol=1e-4, atol=1e-5)

    # Free input vectors give states of their own and leave the tokens before them unchanged.
    soft = torch.cat([model.embed_tokens(prompt), torch.randn(1, 3, 16, generator=generator)], 1)
    found = taps(model(inputs_embeds=soft, output_hidden_states=True))
    torch.testing.assert_close(found[:, :7], encoded[:, :7], rtol=1e-4, atol=1e-5)
    assert (found[:, 7:] - encoded[:, 7:]).abs().max() > 1e-2


def test_denoise_call_order_and_uncopied_conditioning(transformer):
    config = k2.SamplingConfig(steps=2, guidance=1.0, mu=1.15, width=64, height=64)
    cond, uncond, seen = conditioning(1, 7), conditioning(2, 4), []

    def wrapper(**kwargs):
        seen.append(kwargs["encoder_hidden_states"].untyped_storage().data_ptr())
        return transformer(**kwargs)

    k2.denoise(wrapper, k2.initial_noise([1, 2], config, torch.float32, "cpu"), config.sigmas(), config, cond, uncond)
    assert seen == [c.embeds.untyped_storage().data_ptr() for c in (cond, uncond)] * 2


def test_scaled_fp8_text_encoder_file(tmp_path):
    import json

    from transformers import Qwen3VLConfig, Qwen3VLModel

    text = {**k2.QWEN3_VL_4B_TEXT, "vocab_size": 64, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "rope_scaling": {"rope_type": "default", "mrope_interleaved": True, "mrope_section": [2, 1, 1]}}  # fmt: skip
    vision = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=16, deepstack_visual_indexes=[0])
    torch.manual_seed(0)
    reference = Qwen3VLModel(Qwen3VLConfig(text_config=text, vision_config=vision)).eval()
    state, scale = {}, 0.01
    note = json.dumps({"format": "float8_e4m3fn", "full_precision_matrix_mult": False}).encode().ljust(64, b"\0")
    for key, value in reference.state_dict().items():
        name = "model." + key.removeprefix("language_model.")
        if name.endswith("_proj.weight"):
            small = (value / scale).to(torch.float8_e4m3fn)
            value.copy_(small.float() * scale)
            state[name], state[name + "_scale"] = small, torch.tensor(scale)
            state[name.removesuffix(".weight") + ".comfy_quant"] = torch.tensor(list(note), dtype=torch.uint8)
        else:
            state[name] = value.contiguous()
    file = tmp_path / "te.safetensors"
    save_file(state, file)
    with pytest.raises(k2.WeightFormatError, match="quantized"):
        k2.inspect_weights([file])
    model = k2.load_text_model(file, "cpu", torch.float32, text).eval()
    half = k2.load_text_model(file, "cpu", torch.bfloat16, text)
    assert {p.dtype for p in half.parameters()} == {torch.bfloat16}
    assert torch.equal(half.rotary_emb.inv_freq, reference.language_model.rotary_emb.inv_freq)
    assert not any(t.is_meta for t in (*half.parameters(), *half.buffers()))
    assert model.rotary_emb.inv_freq[1].item() == pytest.approx(5e6 ** (-2 / 8))
    ids, positions = torch.arange(6)[None], torch.arange(6)[None, None].expand(3, 1, -1)
    mask = torch.ones(1, 6, dtype=torch.bool)
    with torch.no_grad():
        a, b = (m(input_ids=ids, attention_mask=mask, position_ids=positions, output_hidden_states=True).hidden_states
                for m in (model, reference))  # fmt: skip
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y)
    save_file({k: v for k, v in state.items() if ".visual." not in k}, tmp_path / "qwen3.safetensors")
    with pytest.raises(k2.WeightFormatError, match="not Qwen3-VL"):
        k2.load_text_model(tmp_path / "qwen3.safetensors", "cpu", torch.float32, text)


def test_missing_component_is_not_downloaded():
    with pytest.raises(FileNotFoundError, match="downloads are disabled"):
        k2.local_model("Qwen/Qwen-Image", "vae")


def test_component_record_does_not_publish_local_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(k2, "sha256_file", lambda path: "0" * 64)
    file = tmp_path / "w.safetensors"
    save_file({"a": torch.ones(1)}, file)
    record = k2.component_record("m", str(file), [file], torch.bfloat16)
    assert record["source"] == "local:w.safetensors" and record["precision"] == "f32"


# Hand-over, adapter and annealing arms


def test_handover_segments_keep_exact_boundaries_and_share_a_prefix():
    raw, turbo = (k2.NATIVE_CONFIGS[v].sigmas() for v in ("raw", "turbo"))
    one, two = k2.handover_segments(raw, turbo, 1), k2.handover_segments(raw, turbo, 2)
    assert torch.equal(one[0], two[0])
    assert [len(s) - 1 for s in two] == [6, 6]
    assert [float(s[-1]) for s in two] == [float(turbo[1]), float(turbo[2])] and float(two[1][0]) == float(turbo[1])
    # The nearest Raw sigma is another value and stays beyond the boundary.
    assert float(raw[11]) < float(turbo[2]) < float(raw[10])
    head, _ = k2.split_sigmas(raw, float(turbo[1]))
    assert torch.equal(one[0], head)
    for steps in (0, 8):
        with pytest.raises(ValueError):
            k2.handover_segments(raw, turbo, steps)


def adapter_state(transformer, prefix="transformer."):
    g = torch.Generator().manual_seed(3)
    state = {}
    for name, module in transformer.named_modules():
        if isinstance(module, torch.nn.Linear):
            state[f"{prefix}{name}.lora_A.weight"] = torch.randn(2, module.in_features, generator=g)
            state[f"{prefix}{name}.lora_B.weight"] = torch.randn(module.out_features, 2, generator=g) * 0.1
    return state


def test_adapter_equals_merged_weights_and_leaves_no_trace(transformer, tmp_path):
    import copy

    from semantic_expansion.backends.lora import Lora, read_pairs

    state = adapter_state(transformer)
    file = tmp_path / "adapter.safetensors"
    save_file(state, file)
    with pytest.raises(ValueError, match="not a known adapter"):
        Lora.load(file, transformer)
    lora = Lora.load(file, transformer, known={k2.sha256_file(file): "test"})
    merged = copy.deepcopy(transformer)
    for name, (down, up, scale) in read_pairs(state).items():
        merged.get_submodule(name).weight.data += scale * up @ down
    config = k2.SamplingConfig(steps=2, guidance=0.0, mu=1.15, width=64, height=64)
    noise, cond = k2.initial_noise([5], config, torch.float32, "cpu"), conditioning(1, 7)
    before = k2.denoise(transformer, noise, config.sigmas(), config, cond)
    with lora.active():
        on = k2.denoise(transformer, noise, config.sigmas(), config, cond)
    torch.testing.assert_close(on, k2.denoise(merged, noise, config.sigmas(), config, cond), rtol=1e-4, atol=1e-4)
    assert not torch.allclose(on, before)
    assert torch.equal(k2.denoise(transformer, noise, config.sigmas(), config, cond), before)


def test_adapter_rejects_unknown_tensors_and_shapes(transformer):
    from semantic_expansion.backends.lora import Lora, read_pairs

    state = adapter_state(transformer)
    with pytest.raises(ValueError, match="unexpected"):
        read_pairs({**state, "transformer.img_in.dora_scale": torch.ones(1)})
    assert read_pairs({**state, "transformer.img_in.alpha": torch.tensor(1.0)})["img_in"][2] == 0.5
    with pytest.raises(ValueError, match="do not fit"):
        Lora("x", "0" * 64, {"img_in": (torch.ones(2, 3), torch.ones(4, 2), 1.0)}, transformer)
    with pytest.raises(ValueError, match="not a linear layer"):
        Lora("x", "0" * 64, {"absent": (torch.ones(2, 3), torch.ones(4, 2), 1.0)}, transformer)


@pytest.mark.parametrize("structure", ["independent", "shared"])
def test_annealing_rule(structure):
    from semantic_expansion.annealing import Annealing

    rule, cond = Annealing(structure, 0.6, 0.9, 0.25), conditioning(1, 7)
    assert [rule.gamma(s) for s in (1.0, 0.9, 0.6, 0.0)] == [0, 0, 1, 1] and rule.gamma(0.75) == pytest.approx(0.5)
    assert rule.apply(cond, 0.5, [1], 0) is cond
    pair = rule.apply(cond, 0.75, [1, 2], 3)
    assert torch.equal(pair.embeds[1:], rule.apply(cond, 0.75, [2], 3).embeds)
    assert not torch.equal(pair.embeds[0], pair.embeds[1])
    assert not torch.equal(rule.apply(cond, 0.75, [1], 4).embeds[0], pair.embeds[0])
    # Padding stays, and the statistics of the valid tokens are kept.
    assert torch.equal(pair.embeds[0, 7:], cond.embeds[0, 7:])
    axes = (0, 2) if structure == "shared" else (0, 1, 2)
    for statistic in (torch.mean, torch.std):
        torch.testing.assert_close(statistic(pair.embeds[0, :7], axes), statistic(cond.embeds[0, :7], axes), atol=1e-5, rtol=1e-4)
    # With g = 0 no text is left, and the scale has no effect.
    other = Annealing(structure, 0.6, 0.9, 2.0)
    a, b = rule.apply(cond, 1.0, [1], 0).embeds, other.apply(cond, 1.0, [1], 0).embeds
    assert torch.equal(a, b)
    if structure == "shared":
        z = (a[0, :7] - a[0, :7].mean((0, 2), keepdim=True)) / a[0, :7].std((0, 2), keepdim=True)
        torch.testing.assert_close(z[:, 0], z[:, 2], atol=1e-4, rtol=1e-4)


def test_shared_noise_is_matched_at_the_fused_text(transformer):
    from semantic_expansion.annealing import Annealing, match_scale

    target = Annealing("independent", 0.6, 0.9, 0.25)
    sigmas = k2.NATIVE_CONFIGS["turbo"].sigmas().tolist()
    found, record = match_scale(transformer, conditioning(1, 7), Annealing("shared", 0.6, 0.9, 0.25), target, sigmas, [1, 2])
    steps = record["matched_steps"]
    assert steps == [3, 4, 5][: len(steps)] and record["change"][-1] == 0
    mean = {k: sum(record[k][i] for i in steps) for k in ("target_change", "change")}
    assert mean["change"] == pytest.approx(mean["target_change"], rel=0.02)
    assert found.structure == "shared"
