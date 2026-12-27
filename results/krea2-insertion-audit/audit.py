"""Trace what marked-phrase expansion sends to the Krea 2 text encoder (CPU, no model weights).

Real parts: the ComfyUI Krea 2 tokenizer, the node code (parsing, splice, targets, weights) and the ComfyUI
decoder and image-transformer classes. Replaced parts: the names come from a fixed table instead of the encoder,
and the two network checks use small random weights. They show the structure of the computation, not image quality.

    python audit.py --node-root <ComfyUI-ScaleLockedResidualDiffusion> --comfy-root <ComfyUI> --out audit.json
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--node-root", required=True)
ap.add_argument("--comfy-root", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.environ["COMFY_ROOT"] = a.comfy_root
sys.path.insert(0, str(Path(a.node_root) / "tests"))
sys.argv = sys.argv[:1]
import test_krea2_semantic_expand as T  # noqa: E402  (the node's own test harness)
import torch  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.text_encoders.llama as llama  # noqa: E402
from comfy.ldm.krea2.model import SingleStreamDiT  # noqa: E402

exp, sem, nodes = T.exp, T.sem, T.nodes
tok = T._tokenizer()
hf = tok.qwen3vl_4b.tokenizer
MANY = 10 ** 6
NAMES = {
    "a summer dress": "Sundress", "a piece of jewelry": "Pearl Necklace", "a handbag": "Tote Bag",
    "a tropical garden": "Bali Garden", "tropical plants": "Staghorn Fern", "flowering shrubs": "Hibiscus",
    "palm trees": "Coconut Palm", "climbing plants": "Bougainvillea", "exotic flowers": "Bird of Paradise",
    "small tropical bird": "Toucan", "a garden ornament": "Stone Lantern", "a water feature": "Koi Pond",
    "a traditional building": "Balinese Temple", "a roofing material": "Thatch",
    "an architectural feature": "Carved Archway", "a decorative window": "Stained Glass Window",
    "outdoor table": "Teak Bistro Table", "a tropical fruit": "Rambutan", "a local beverage": "Coconut Water",
    "a ceramic vessel": "Celadon Vase", "a flower arrangement": "Ikebana", "a mountain formation": "Karst Tower",
    "a coastal settlement": "Fishing Village", "a small boat": "Jukung"}
GARDEN = (
    "A cinematic photograph of a young woman wearing [[a summer dress]] and [[a piece of jewelry]], carrying "
    "[[a handbag]] while walking through [[a tropical garden]] filled with [[tropical plants]], [[flowering shrubs]], "
    "[[palm trees]], [[climbing plants]] and [[exotic flowers]]. A [[small tropical bird]] sits on [[a garden ornament]] "
    "beside [[a water feature]]. Behind her stands [[a traditional building]] with [[a roofing material]], "
    "[[an architectural feature]] and [[a decorative window]]. A nearby [[outdoor table]] holds [[a tropical fruit]], "
    "[[a local beverage]], [[a ceramic vessel]] and [[a flower arrangement]]. In the distance, [[a mountain formation]] "
    "rises above [[a coastal settlement]], with [[a small boat]] visible on the water.")


def ids_of(tokens):
    return [int(t[0]) for t in tokens["qwen3vl_4b"][0]]


def pieces(ids):
    return [b.decode("utf-8", "replace") for b in exp._token_bytes_native(tok, hf, ids)]


def stub():
    return T._answers(lambda phrase, slot, seed: NAMES.get(phrase, "Toucan"))


def expand(text):
    backend = stub()
    tokens, expanded, report = T._resolve(text, backend, max_marked_phrases=MANY)
    return ids_of(tokens), expanded, report, backend


def node(text, **kw):
    """The node's encode function, with the fixed names and a stand-in for the encoder states."""
    real = exp.resolve_and_tokenize
    exp.resolve_and_tokenize = lambda c, t, cfg, **k: real(
        c, t, cfg, prefix_cache=exp.PrefixKVCache(), pool_cache=exp.PoolCache(),
        backend_factory=lambda c, t: stub(), **k)
    try:
        out = nodes.encode_semantic(T._FakeClip(), text, **kw,
                                    semantic_expand_cfg=exp.ExpandConfig(enabled=True, max_marked_phrases=MANY))
        rep = json.loads(out[2])
        return {"text": out[3], "groups": {g["name"]: g["pieces"] for g in rep.get("groups", ())},
                "warnings": rep["semantic_expansion"]["warnings"]}
    except ValueError as exc:
        return {"error": str(exc)}
    finally:
        exp.resolve_and_tokenize = real


def plain(text):
    return ids_of(tok.tokenize_with_weights(text.replace("[[", "").replace("]]", "")))


out = {}

# One marker, complete token sequence behind the removed template prefix.
ids, text, rep, backend = expand("A greenhouse filled with [[tropical plants]]")
end = sem.template_end(ids)
base = plain("A greenhouse filled with [[tropical plants]]")
out["greenhouse"] = {
    "expanded_text": text, "rows": pieces(ids)[end:], "phrase_rows": rep.entries[0].phrase_rows,
    "name_rows": rep.entries[0].candidate_rows, "rows_without_expansion": len(base) - end,
    "rows_before_first_difference": next(i for i, (x, y) in enumerate(zip(ids, base)) if x != y) - end,
    "request_behind_the_stored_instruction": "".join(pieces(backend.gen_calls[0][3]))}

# The long example.
ids, text, rep, _ = expand(GARDEN)
base = plain(GARDEN)
name_rows = sum(len(e.candidate_rows) for e in rep.entries)
out["garden"] = {
    "markers": len(rep.entries), "expanded_text": text, "rows_plain": len(base) - end, "rows_expanded": len(ids) - end,
    "name_rows": name_rows, "separator_rows": len(ids) - len(base) - name_rows,
    "phrase_rows": sum(len(e.phrase_rows) for e in rep.entries),
    "rows_before_first_difference": next(i for i, (x, y) in enumerate(zip(ids, base)) if x != y) - end}

out["punctuation"] = {t: expand(t)[1] for t in (
    "[[tropical plants]]", "[[tropical plants]]\nnext", "(with [[tropical plants]])", "[[small tropical bird]]'s nest",
    "\"[[tropical plants]]\" sign", "[[tropical plants]]-filled room", "[[tropical plants]] and a pot")}

# Alignment with many markers: every reported row must decode to its own phrase or name.
out["alignment"] = []
phrases = list(NAMES)
for count in (1, 4, 5, 8, 16, 32, 64, 128, 256):
    ids, text, rep, _ = expand(", ".join(f"thing {i} [[{phrases[i % len(phrases)]}]] by a wall" for i in range(count)))
    ps = pieces(ids)
    wrong = sum("".join(ps[end + r] for r in e.candidate_rows) != e.raw_answer
                or "".join(ps[end + r] for r in e.phrase_rows).strip() != e.phrase for e in rep.entries)
    user = "".join(ps).split("user\n", 1)[1].rsplit("<|im_end|>\n<|im_start|>assistant", 1)[0]
    out["alignment"].append({"markers": count, "rows": len(ids) - end, "wrong_rows": wrong,
                             "ids_rebuild_text": user == text})

out["weights"] = {t: node(t, inline_weights=True) for t in (
    "([[tropical plants]]:1.4) by a pot", "a [[tropical plants]](pot:1.3) end",
    "(red pot:1.2), [[tropical plants]], (blue pot:1.3), [[palm trees]]")}
out["targets"] = {t: node(t, targets=g) for t, g in (
    ("Staghorn Fern, [[tropical plants]], tropical plants", "a: tropical plants"),
    ("red [[flowers]] in a pot", "a: red flowers in a pot"), ("red [[flowers]] in a pot ", "a: [[flowers]]"))}
wild = "a [[red dress]] and [[palm trees]]"
record = json.dumps({"format": "wildcard_provenance", "version": 1, "provider": "audit", "untraceable": [],
                     "text_sha256": hashlib.sha256(wild.encode()).hexdigest(), "text_length": len(wild),
                     "expansions": [{"id": 0, "parent": None, "token": "__color__", "start": 4, "end": 7, "text": "red"}]})
out["wildcard_inside_marker"] = node(wild, wildcard_provenance=record)

# The encoder is causal: an insertion changes no row before it and every row behind it.
torch.manual_seed(0)
cfg = llama.Qwen3VL_4BConfig(vocab_size=200, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2)
cfg.head_dim = 16
if cfg.rope_dims:
    cfg.rope_dims = [4, 2, 2]
enc = llama.Llama2_(cfg, device="cpu", dtype=torch.float32, ops=comfy.ops.disable_weight_init)
dit = SingleStreamDiT(features=128, txtdim=40, heads=4, kvheads=2, layers=3, txtheads=2, txtkvheads=2, device="cpu",
                      dtype=torch.float32, operations=comfy.ops.disable_weight_init)
for net in (enc, dit):
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.15)
with torch.no_grad():
    x = torch.randint(0, 200, (1, 20))
    y = torch.cat((x[:, :12], torch.randint(0, 200, (1, 6)), x[:, 12:]), 1)
    hx, hy = enc(x)[0], enc(y)[0]
    img, t, c = torch.randn(1, 16, 8, 8), torch.tensor([0.7]), torch.randn(1, 20, 480)
    v = dit(img, t, c)
    out["structure"] = {
        "encoder_max_change_before_insertion": float((hx[:, :12] - hy[:, :12]).abs().max()),
        "encoder_relative_change_behind_insertion": float((hx[:, 12:] - hy[:, 18:]).norm() / hx[:, 12:].norm()),
        "image_relative_change_after_shuffling_text_rows":
            float((v - dit(img, t, c[:, torch.randperm(20)])).abs().max() / v.abs().max()),
        "image_relative_change_after_removing_one_row":
            float((v - dit(img, t, c[:, :19])).abs().max() / v.abs().max())}
Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
