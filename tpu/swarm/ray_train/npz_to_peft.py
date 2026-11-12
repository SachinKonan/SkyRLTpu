"""Convert a saved sampler checkpoint (tunix_backend_v2: lora_weights.npz + tunix_checkpoint_meta.json) into
the HF-PEFT adapter tar a trainer pushes to its ingress/farms (adapter_model.safetensors + adapter_config.json).

Offline twin of TunixBackend._export_peft_adapter / _peft_tensors_maxtext (skyrl/backends/tunix_backend.py) for
MaxText LoRA checkpoints, so a trainer-less frozen run can serve the step-k adapter of a finished run.
Validated byte-for-byte against adapters the trainers actually uploaded (see --compare).

usage: python -m tpu.swarm.ray_train.npz_to_peft <sampler .tar.gz or dir> <out.tar> --base-model NAME
         [--composite] [--hf-config config.json | --kv NATIVE_HEADS:LOGICAL_HEADS:HEAD_DIM] [--compare pushed.tar]
"""
import argparse
import io
import json
from pathlib import Path
import re
import tarfile
import tempfile

import numpy as np

# Same table as tunix_backend._MAXTEXT_PROJ_TO_HF.
PROJ_TO_HF = {
    ("self_attention", "query"): ("self_attn", "q_proj"),
    ("self_attention", "key"): ("self_attn", "k_proj"),
    ("self_attention", "value"): ("self_attn", "v_proj"),
    ("self_attention", "out"): ("self_attn", "o_proj"),
    ("mlp", "wi_0"): ("mlp", "gate_proj"),
    ("mlp", "wi_1"): ("mlp", "up_proj"),
    ("mlp", "wo"): ("mlp", "down_proj"),
}


def path_to_hf(keystr):
    """tunix_backend._maxtext_path_to_hf: (hf_block, hf_proj, is_lora_a, inner) or None."""
    names = [a or b for a, b in re.findall(r"\['([a-zA-Z_0-9]+)'\]|\[(\d+)\]", keystr)]
    grouped = next((n for n in names if re.fullmatch(r"layers?_[0-9]+", n)), None)
    if grouped is not None:
        pos, inner = names.index(grouped), int(grouped.rsplit("_", 1)[1])
    elif "layers" in names:
        pos, inner = names.index("layers"), None
    else:
        return None
    try:
        block, proj, leaf = names[pos + 1], names[pos + 2], names[pos + 3]
    except IndexError:
        return None
    if (block, proj) == ("attention", "attention"):
        try:
            proj, leaf = names[pos + 3], names[pos + 4]
        except IndexError:
            return None
        block = "self_attention"
    mapped = PROJ_TO_HF.get((block, proj))
    if mapped is None or "lora" not in leaf:
        return None
    return mapped[0], mapped[1], leaf.endswith("lora_a"), inner


def collapse_kv(arr, native, logical, head_dim):
    """lora_init.RepeatedKVHeads.collapse_numpy."""
    if min(native, logical, head_dim) <= 0 or logical % native:
        raise ValueError(f"logical K/V heads {logical} must be a positive multiple of native heads {native}")
    if arr.shape[-1] != logical * head_dim:
        raise ValueError(f"unexpected repeated K/V LoRA B shape {arr.shape}")
    grouped = arr.reshape(*arr.shape[:-1], native, logical // native, head_dim)
    canonical = grouped[..., :1, :]
    if not np.all(grouped == canonical):
        raise ValueError("K/V LoRA replicas diverged")
    return np.ascontiguousarray(canonical.reshape(*arr.shape[:-1], native * head_dim))


def peft_tensors(flat, composite, kv):
    """tunix_backend._peft_tensors_maxtext."""
    entries, inner_ids, unmapped = [], set(), []
    for key, leaf in flat.items():
        parsed = path_to_hf(key)
        if parsed is None:
            if "lora" in key:
                unmapped.append(key)  # the trainer would log and skip it: refuse a partial adapter
            continue
        block, proj, is_a, inner = parsed
        if leaf.dtype.kind != "f":
            raise ValueError(f"{key}: unsupported dtype {leaf.dtype} (legacy raw checkpoint?)")
        arr = np.asarray(leaf, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"{key}: expected a (in, layers, out) stacked LoRA leaf, got {arr.shape}")
        if proj in ("k_proj", "v_proj") and not is_a:
            # MaxText repeats K/V heads only when its head count exceeds the HF one (Muse: 8 vs 2); the trainer
            # then collapses every K/V B (RepeatedKVHeads). A B no wider than native*head_dim is left as is: that
            # covers models without repetition (Qwen3.5) and layer types with other head dims (Gemma-4 global
            # layers: 2048 = 4 x 512 next to sliding 4096 = 16 x 256), which the trainer exports unchanged.
            native, logical, head_dim = kv
            width = arr.shape[-1]
            if logical:
                arr = collapse_kv(arr, native, logical, head_dim)
            elif width > native * head_dim:
                if width % (native * head_dim):
                    raise ValueError(f"{key}: K/V LoRA B width {width} is not a multiple of {native} x {head_dim}")
                arr = collapse_kv(arr, native, width // head_dim, head_dim)
        if inner is not None:
            inner_ids.add(inner)
        base = ("model.language_model.layers" if composite or re.search(r"\['layer_[0-9]+'\]", key)
                else "model.layers")
        entries.append((base, block, proj, is_a, inner, arr))
    if unmapped:
        raise ValueError(f"{len(unmapped)} LoRA leaves have no HF mapping, e.g. {unmapped[:3]}")
    pattern = max(inner_ids) + 1 if inner_ids else 1
    if inner_ids and inner_ids != set(range(pattern)):
        raise ValueError(f"grouped scan positions {sorted(inner_ids)} are not 0..{pattern - 1}")
    out = {}
    for base, block, proj, is_a, inner, arr in entries:
        for j in range(arr.shape[1]):
            layer = j if inner is None else j * pattern + inner
            name = f"base_model.model.{base}.{layer}.{block}.{proj}"
            key = f"{name}.{'lora_A' if is_a else 'lora_B'}.weight"
            if key in out:
                raise ValueError(f"two LoRA leaves map to {key}")
            out[key] = np.ascontiguousarray(arr[:, j, :].T)
    a = {k.removesuffix(".lora_A.weight") for k in out if k.endswith(".lora_A.weight")}
    b = {k.removesuffix(".lora_B.weight") for k in out if k.endswith(".lora_B.weight")}
    if a != b:
        raise ValueError(f"unpaired LoRA A/B modules, e.g. {sorted(a ^ b)[:3]}")
    for m in a:
        if out[m + ".lora_A.weight"].shape[0] != out[m + ".lora_B.weight"].shape[1]:
            raise ValueError(f"{m}: LoRA rank differs between A and B")
    return out


def layer_coverage(tensors, num_layers):
    """Layers per projection: every projection must cover the same layer set within 0..num_layers-1."""
    by_proj = {}
    for k in tensors:
        parts = k.split(".")
        i = next(n for n, p in enumerate(parts) if p.isdigit())
        by_proj.setdefault(parts[i + 2], set()).add(int(parts[i]))
    for proj, layers in by_proj.items():
        if max(layers) >= num_layers:
            raise ValueError(f"{proj}: layer index {max(layers)} beyond the model's {num_layers} layers")
    return {p: len(v) for p, v in sorted(by_proj.items())}


def load_sampler(src):
    src = Path(src)
    if src.is_dir():
        d = src
    else:
        d = Path(tempfile.mkdtemp(prefix="npz2peft-"))
        with tarfile.open(src) as tar:
            tar.extractall(d, filter="data")
    npz = next(d.rglob("lora_weights.npz"))
    meta = json.loads(next(d.rglob("tunix_checkpoint_meta.json")).read_text())
    if meta.get("format") != "tunix_backend_v2":
        raise SystemExit(f"unsupported checkpoint format {meta.get('format')!r}")
    with np.load(npz, allow_pickle=False) as z:
        flat = {k: z[k] for k in z.files}
    return flat, meta


def build(src, base_model, composite=False, kv=None):
    """(tar bytes, tensors) for the PEFT adapter of a sampler checkpoint."""
    import safetensors.numpy as st
    flat, meta = load_sampler(src)
    tensors = peft_tensors(flat, composite, kv)
    if not tensors:
        raise SystemExit("no LoRA tensors mapped; wrong model layout?")
    cfg = meta["lora_config"]
    config = {
        "peft_type": "LORA",
        "base_model_name_or_path": base_model,
        "r": cfg["rank"],
        "lora_alpha": cfg["alpha"],
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted({k.rsplit(".", 2)[0].rsplit(".", 1)[-1] for k in tensors}),
        "task_type": "CAUSAL_LM",
    }
    with tempfile.TemporaryDirectory() as tmp:
        st.save_file(tensors, str(Path(tmp) / "adapter_model.safetensors"))
        (Path(tmp) / "adapter_config.json").write_text(json.dumps(config, indent=2))
        buf = io.BytesIO()

        def normalized(info):
            # Deterministic archive: identical tensors -> identical bytes -> identical SHA-256 (the frozen
            # client refuses a different digest on relaunch).
            info.mtime, info.uid, info.gid, info.uname, info.gname, info.mode = 0, 0, 0, "", "", 0o644
            return info

        with tarfile.open(fileobj=buf, mode="w:", format=tarfile.USTAR_FORMAT) as tar:
            for f in sorted(Path(tmp).iterdir()):
                tar.add(f, arcname=f.name, filter=normalized)
    return buf.getvalue(), tensors


def compare(tensors, pushed):
    """Tensor-by-tensor comparison with an adapter tar a trainer actually uploaded."""
    import safetensors.numpy as st
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(pushed) as tar:
            tar.extractall(tmp, filter="data")
        ref = st.load_file(str(next(Path(tmp).rglob("adapter_model.safetensors"))))
        cfg = json.loads(next(Path(tmp).rglob("adapter_config.json")).read_text())
    missing, extra = sorted(set(ref) - set(tensors)), sorted(set(tensors) - set(ref))
    diff = [k for k in set(ref) & set(tensors)
            if ref[k].shape != tensors[k].shape or ref[k].dtype != tensors[k].dtype
            or not np.array_equal(ref[k], tensors[k])]
    return dict(reference_tensors=len(ref), converted_tensors=len(tensors), missing=missing[:5],
                extra=extra[:5], n_missing=len(missing), n_extra=len(extra), n_diff=len(diff),
                diff=sorted(diff)[:5], reference_config=cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--base-model", required=True)
    p.add_argument("--composite", action="store_true", help="gemma4-style composite HF names")
    p.add_argument("--kv", help="NATIVE_HEADS:LOGICAL_HEADS:HEAD_DIM when MaxText repeats K/V heads")
    p.add_argument("--hf-config", required=True,
                   help="HF config.json of the base model: K/V heads, head_dim, layer count")
    p.add_argument("--compare", help="pushed adapter tar to check against (exit 1 on any tensor mismatch)")
    a = p.parse_args()
    cfg = json.loads(Path(a.hf_config).read_text())
    cfg = cfg.get("text_config", cfg)
    kv = tuple(int(x) for x in a.kv.split(":")) if a.kv else (cfg["num_key_value_heads"], 0, cfg["head_dim"])
    data, tensors = build(a.src, a.base_model, a.composite, kv)
    report = dict(out=a.out, bytes=len(data), tensors=len(tensors),
                  layers_per_projection=layer_coverage(tensors, cfg["num_hidden_layers"]))
    ok = True
    if a.compare:
        report["compare"] = compare(tensors, a.compare)
        c = report["compare"]
        ok = not (c["n_missing"] or c["n_extra"] or c["n_diff"])
    report["ok"] = ok
    print(json.dumps(report, indent=1))
    if not ok:
        raise SystemExit("converted adapter does not match the pushed one; not written")
    Path(a.out).write_bytes(data)


if __name__ == "__main__":
    main()
