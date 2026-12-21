"""Recover a single qwen4exp draft block as an upstream Mtp source.

GGUF stores projections concatenated, norm scales already shifted and
gate/up experts separately. Stream one expert at a time into temporary
BF16 files. The existing pack writer owns the final Q8_0 and Q2_0 encoding.
"""
import hashlib
import json

import numpy as np

from checkpoint_tensors import INDEXER_QK, LAYER
from gguf_reader import GGUFFile
from model_sections import MTP_EXPERTS, _dequantize, bf16_bytes, expand_shards


GEOMETRY = tuple("qwen4exp." + key for key in (
    "embedding_length", "expert_count", "expert_feed_forward_length", "expert_shared_feed_forward_length",
    "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
    "attention.indexer.head_count", "attention.indexer.key_length", "hyper_connection.count", "hyper_connection.low_rank",
))


def draft_source(path, kv, *, required=True):
    """Prefer a single embedded layer. Never pick a neighboring model by glob."""
    layers = kv.get("qwen4exp.nextn_predict_layers", 0)
    if layers == 1:
        return path
    if layers:
        raise ValueError("expected one Qwen4 MTP layer")
    name = kv.get("general.name")
    if not name or "/" in name or "\\" in name:
        raise ValueError("missing Qwen4 MTP layer and usable model name")
    draft = path.with_name(f"mtp-{name}-Q8_0.gguf")
    if not draft.is_file():
        if not required:
            return None
        raise ValueError(f"--spec requires an embedded Qwen4 MTP layer or {draft.name}")
    meta = GGUFFile(draft).metadata
    if (meta.get("qwen4exp.nextn_predict_layers") != 1 or
            meta.get("qwen4exp.block_count") != kv["qwen4exp.block_count"] + 1 or
            any(k not in kv or meta.get(k) != kv[k] for k in ("general.architecture", "general.name", *GEOMETRY))):
        raise ValueError(f"incompatible Qwen4 MTP file: {draft.name}")
    return draft


def split_eh(eh):
    if eh.ndim != 2 or eh.shape[1] != 2 * eh.shape[0]:
        raise ValueError("invalid draft embedding/hidden projection")
    return np.split(eh, 2, axis=1)


def export_nextn(path, dest):
    files = [GGUFFile(p) for p in expand_shards(path)]
    kv = files[0].metadata
    if kv.get("general.architecture") != "qwen4exp" or kv.get("qwen4exp.nextn_predict_layers") != 1:
        raise ValueError("expected one embedded qwen4exp next-n layer")

    def dim(key):
        return kv["qwen4exp." + key]

    prefix = f"blk.{dim('block_count') - 1}."
    table = {}
    for f in files:
        for t in f.tensors:
            if t.name.startswith(prefix):
                key = t.name[len(prefix):]
                if key in table:
                    raise ValueError(f"duplicate draft tensor {key}")
                table[key] = f, t

    def read(name, shape, expert=None):
        if name + ".weight" not in table:
            raise ValueError(f"missing draft tensor {name}")
        f, t = table[name + ".weight"]
        size = t.expected_bytes()
        if not size or tuple(reversed(t.shape)) != shape:
            raise ValueError(f"invalid draft tensor {name}, expected {shape}")
        offset = f.data_start + t.offset
        if expert is not None:
            if size % shape[0]:
                raise ValueError("invalid expert stride")
            size //= shape[0]
            offset += expert * size
            shape = shape[1:]
        raw = np.fromfile(f.path, dtype=np.uint8, offset=offset, count=size)
        if raw.size != size:
            raise ValueError("truncated draft tensor")
        return _dequantize(raw, t.type_name).reshape(shape)

    manifest = []

    def write(name, shape, parts):
        file = name + ".bf16"
        digest = hashlib.sha256()
        with (dest / file).open("xb") as out:
            for part in parts:
                raw = bf16_bytes(np.ascontiguousarray(part, dtype=np.float32).view(np.uint8), "F32")
                digest.update(raw)
                out.write(raw)
            if out.tell() != 2 * int(np.prod(shape)):
                raise ValueError(f"bad shape for {name}")
        manifest.append(dict(name=name, file=file, shape=shape, sha256=digest.hexdigest()))

    def put(name, a):
        # Mtp applies +1 to every vector. Shared gate is a matrix.
        write("mtp." + name, a.shape, [a - 1 if a.ndim == 1 else a])

    h, n, ff = dim("embedding_length"), dim("expert_count"), dim("expert_feed_forward_length")
    hc, rank = dim("hyper_connection.count"), dim("hyper_connection.low_rank")
    width = h * hc
    dk = dim("attention.key_length")
    q, kvw = dim("attention.head_count") * dk, dim("attention.head_count_kv") * dk
    sh = dim("expert_shared_feed_forward_length")
    ik = dim("attention.indexer.key_length")
    iq = dim("attention.indexer.head_count") * ik
    emb, hidden = split_eh(read("nextn.eh_proj", (h, h * 2)))
    put("fc_embedding.weight", emb)
    put("fc_hidden.weight", hidden)
    put("pre_fc_norm_embedding.weight", read("nextn.enorm", (h,)))
    put("pre_fc_norm_hidden.weight", read("nextn.hnorm", (width,)))
    for src, target in [("nextn.hc_head", "hyper_connection_mixer"),
                        ("hc_attn", "layers.0.attn_hyper_connection"),
                        ("hc_ffn", "layers.0.mlp_hyper_connection")]:
        if src.startswith("nextn"):
            down = read(src + "_down", (rank, width))
        else:
            fused = read(src + "_down_inject", (rank + hc, width))
            down = fused[:rank]
            put(target + ".block_inject_weight.weight", fused[rank:])
        put(target + ".input_mix_weight_down.weight", down)
        put(target + ".input_mix_weight_up.weight", read(src + "_up", (width, rank)))
        put(target + ".hc_norm.weight", read(src + "_norm", (width,)))
    shapes = {"attn_k": (kvw, h), "attn_v": (kvw, h), "attn_q": (2 * q, h),
              "attn_output": (h, q), "attn_q_norm": (dk,), "attn_k_norm": (dk,),
              "ffn_gate_inp": (n, h), "ffn_gate_inp_shexp": (h,),
              "ffn_down_shexp": (h, sh), "ffn_gate_shexp": (sh, h), "ffn_up_shexp": (sh, h),
              "indexer.q_norm": (ik,), "indexer.k_norm": (ik,)}
    for target, (source, _, _) in LAYER.items():
        key = source.removesuffix(".weight")
        if key in shapes:
            a = read(key, shapes.pop(key))
            put("layers.0." + target, a.reshape(1, h) if key == "ffn_gate_inp_shexp" else a)
    if shapes:
        raise ValueError(f"missing draft mappings {list(shapes)}")
    put("layers.0." + INDEXER_QK, np.vstack([read("indexer.q_proj", (iq, h)), read("indexer.k_proj", (ik, h))]))
    write(MTP_EXPERTS[0], (n, 2 * ff, h),
          (read(key, (n, ff, h), e) for e in range(n) for key in ("ffn_gate_exps", "ffn_up_exps")))
    write(MTP_EXPERTS[1], (n, h, ff), (read("ffn_down_exps", (n, h, ff), e) for e in range(n)))
    (dest / "mtp-manifest.json").write_text(json.dumps(manifest))
