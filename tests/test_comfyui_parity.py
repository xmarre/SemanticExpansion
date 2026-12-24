"""Compare ComfyUI's Krea 2 transformer with the diffusers model on equal random weights.

Set ``COMFYUI_DIR`` to a ComfyUI checkout to run this test. It needs ComfyUI's Python requirements.
"""

import os
import sys

import pytest
import torch

from semantic_expansion.backends import krea2 as k2

pytestmark = pytest.mark.skipif("COMFYUI_DIR" not in os.environ, reason="COMFYUI_DIR is not set")


@pytest.fixture(scope="module")
def models():
    sys.path.insert(0, os.environ["COMFYUI_DIR"])
    import comfy.cli_args

    comfy.cli_args.args.cpu = True
    import comfy.ops
    from comfy.ldm.krea2.model import SingleStreamDiT
    from diffusers import Krea2Transformer2DModel
    from diffusers.loaders.single_file_utils import convert_krea2_transformer_checkpoint_to_diffusers

    comfy_model = SingleStreamDiT(
        features=256, tdim=16, txtdim=40, heads=2, kvheads=1, layers=3, txtlayers=12, txtheads=2, txtkvheads=2,
        dtype=torch.float32, operations=comfy.ops.disable_weight_init,
    )  # fmt: skip
    generator = torch.Generator().manual_seed(1)
    for p in comfy_model.parameters():
        p.data = torch.randn(p.shape, generator=generator) * (0.5 / p.shape[-1] ** 0.5 if p.ndim > 1 else 0.1)
    state = {k: v.clone().contiguous() for k, v in comfy_model.state_dict().items()}
    model = Krea2Transformer2DModel(
        num_layers=3, attention_head_dim=128, num_attention_heads=2, num_key_value_heads=1, timestep_embed_dim=16,
        intermediate_size=state["blocks.0.mlp.up.weight"].shape[0], text_hidden_dim=40, num_text_layers=12,
        text_num_attention_heads=2, text_num_key_value_heads=2,
        text_intermediate_size=state["txtfusion.refiner_blocks.0.mlp.up.weight"].shape[0],
    )  # fmt: skip
    model.load_state_dict(convert_krea2_transformer_checkpoint_to_diffusers(state), strict=True)
    return comfy_model, model.eval()


@torch.no_grad()
def test_trimmed_comfyui_text_equals_padded_and_masked_text(models):
    comfy_model, model = models
    config = k2.SamplingConfig(1, 0.0, 1.0, width=96, height=64)
    generator = torch.Generator().manual_seed(2)
    text, x = torch.randn(2, 9, 12, 40, generator=generator), torch.randn(2, 16, 8, 12, generator=generator)
    t = torch.tensor([0.7, 0.7])
    comfy_out = comfy_model(x.clone(), t, text.flatten(2))
    # ComfyUI accepts a mask argument and ignores it.
    assert torch.equal(comfy_model(x.clone(), t, text.flatten(2), attention_mask=torch.zeros(2, 9)), comfy_out)

    padded = torch.cat([text[:, :4], torch.full((2, 20, 12, 40), 5.0), text[:, 4:]], dim=1)
    mask = torch.ones(2, 29, dtype=torch.bool)
    mask[:, 4:24] = False
    out = model(
        hidden_states=k2.pack_latents(x), encoder_hidden_states=padded, encoder_attention_mask=mask, timestep=t,
        position_ids=k2.position_ids(29, config, "cpu"), return_dict=False,
    )[0]  # fmt: skip
    torch.testing.assert_close(k2.unpack_latents(out, config), comfy_out, rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_tokens_appended_in_comfyui_equal_tokens_written_into_padding(models):
    comfy_model, model = models
    from nodes import ConditioningConcat

    config = k2.SamplingConfig(1, 0.0, 1.0, width=96, height=64)
    generator = torch.Generator().manual_seed(3)
    text, added = torch.randn(1, 9, 12, 40, generator=generator), torch.randn(1, 3, 12, 40, generator=generator)
    x, t = torch.randn(1, 16, 8, 12, generator=generator), torch.tensor([0.7])
    # The node appends after the suffix and keeps the extra data of the first input.
    joined = ConditioningConcat().concat([[text.flatten(2), {}]], [[added.flatten(2), {}]])[0][0][0]
    assert joined.shape == (1, 12, 480)
    comfy_out = comfy_model(x.clone(), t, joined)

    # Four prompt tokens, three added tokens, padding, five suffix tokens.
    padded = torch.cat([text[:, :4], added, torch.full((1, 17, 12, 40), 5.0), text[:, 4:]], dim=1)
    mask = torch.ones(1, 29, dtype=torch.bool)
    mask[:, 7:24] = False

    def velocity(keep):
        out = model(
            hidden_states=k2.pack_latents(x), encoder_hidden_states=padded, encoder_attention_mask=keep, timestep=t,
            position_ids=k2.position_ids(29, config, "cpu"), return_dict=False,
        )[0]  # fmt: skip
        return k2.unpack_latents(out, config)

    torch.testing.assert_close(velocity(mask), comfy_out, rtol=1e-4, atol=1e-5)
    # Rows that are written but stay closed in the mask have no effect in diffusers. ComfyUI would read them.
    closed = mask.clone()
    closed[:, 4:7] = False
    torch.testing.assert_close(velocity(closed), comfy_model(x.clone(), t, text.flatten(2)), rtol=1e-4, atol=1e-5)
    assert (velocity(closed) - comfy_out).abs().max() > 1e-3


def test_comfyui_does_not_pass_the_text_mask_to_the_model(models):
    import comfy.model_base

    bare = object.__new__(comfy.model_base.Krea2)
    torch.nn.Module.__init__(bare)
    bare.concat_keys, bare.adm_channels = (), 0
    found = comfy.model_base.Krea2.extra_conds(bare, cross_attn=torch.zeros(1, 9, 480), attention_mask=torch.zeros(1, 9), noise=torch.zeros(1, 16, 8, 12), device="cpu")
    assert "c_crossattn" in found and "attention_mask" not in found
