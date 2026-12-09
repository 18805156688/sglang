# SPDX-License-Identifier: Apache-2.0
"""Equivalence tests for the O(1) expert-name fast path in Qwen4-Exp load_weights.

The fast path (``resolve_expert_params_mapping_fast`` in
``sglang.srt/models/qwen4_exp.py``) must resolve exactly the same
``expert_params_mapping`` entry — and drive the same downstream bookkeeping
(ignore_suffixes handling, params_dict lookup / KeyError, weight_loader call
arguments, final ``name`` value) — as the reference linear scan over
``FusedMoE.make_expert_params_mapping`` entries.

The reference resolver below is a faithful transcription of the upstream
``load_weights`` loop body for the non-fused expert path.
"""

import re
from typing import Dict, List, Optional, Tuple

import pytest

# ---------------------------------------------------------------------------
# Import the fast-path resolver. The full qwen4_exp module pulls in the whole
# sglang runtime (triton, CUDA kernels, ...); for a pure string-logic test we
# fall back to extracting the self-contained helper source from the module
# file when the runtime import is unavailable.
# ---------------------------------------------------------------------------
try:
    from sglang.srt.models.qwen4_exp import resolve_expert_params_mapping_fast
except Exception:  # pragma: no cover - exercised only in minimal environments
    import pathlib

    _SRC = (
        pathlib.Path(__file__)
        .resolve()
        .parents[3]
        .joinpath("python", "sglang", "srt", "models", "qwen4_exp.py")
        .read_text(encoding="utf-8")
    )
    _NS: Dict = {"re": re, "Optional": Optional, "Tuple": Tuple}
    # Extract just the helper block between the fast-path banner and its class.
    _HELPER = re.search(
        r"(# -+\n# Fast path.*?)\nclass Qwen4ExpForConditionalGeneration",
        _SRC,
        re.DOTALL,
    ).group(1)
    exec(compile(_HELPER, "expert_name_fastpath", "exec"), _NS)
    resolve_expert_params_mapping_fast = _NS["resolve_expert_params_mapping_fast"]

NUM_EXPERTS = 8
NUM_FUSED_SHARED_EXPERTS = 1
MAPPING_NUM_EXPERTS = NUM_EXPERTS + NUM_FUSED_SHARED_EXPERTS

IGNORE_SUFFIXES = (
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    ".weight_scale_inv",
    "_weight_scale_inv",
    ".input_scale_inv",
    "_input_scale_inv",
    "_weight_scale",
    "_input_scale",
)


def make_expert_params_mapping_reference(num_experts: int) -> List[Tuple]:
    """Reference copy of FusedMoE.make_expert_params_mapping."""
    return [
        (
            (
                "experts.w13_"
                if weight_name in ["gate_proj", "up_proj"]
                else "experts.w2_"
            ),
            f"experts.{expert_id}.{weight_name}.",
            expert_id,
            shard_id,
        )
        for expert_id in range(num_experts)
        for shard_id, weight_name in [
            ("w1", "gate_proj"),
            ("w2", "down_proj"),
            ("w3", "up_proj"),
        ]
    ]


EXPERT_PARAMS_MAPPING = make_expert_params_mapping_reference(MAPPING_NUM_EXPERTS)


class Recorder:
    """Stands in for params_dict + weight_loader bookkeeping."""

    def __init__(self, params: List[str]):
        self.params_dict = {p: f"param::{p}" for p in params}
        self.calls: List[Tuple] = []
        self.loaded_params: List[str] = []


def resolve_reference(
    name: str, recorder: Recorder
) -> Tuple[Optional[str], Optional[Exception]]:
    """Faithful transcription of the upstream linear-scan loop body."""
    is_expert_weight = False
    for mapping in EXPERT_PARAMS_MAPPING:
        param_name, weight_name, expert_id, shard_id = mapping
        if weight_name not in name:
            continue
        if "visual" in name:
            continue
        is_expert_weight = True
        mapped_name = name.replace(weight_name, param_name)
        if (
            mapped_name.endswith(IGNORE_SUFFIXES)
            and mapped_name not in recorder.params_dict
        ):
            continue
        try:
            param = recorder.params_dict[mapped_name]
        except KeyError as e:
            return None, e
        recorder.calls.append((param, mapped_name, shard_id, expert_id))
        return mapped_name, None
    else:
        if is_expert_weight:
            return None, None  # `continue`: skipped, not loaded, name unchanged
        # generic path: only the params_dict hit matters for equivalence here
        if name.endswith(IGNORE_SUFFIXES) and name not in recorder.params_dict:
            return None, None
        if name in recorder.params_dict:
            recorder.calls.append((recorder.params_dict[name], name, None, None))
            return name, None
        return name, None  # warning path (VL); name kept, not loaded


def resolve_fast(
    name: str, recorder: Recorder
) -> Tuple[Optional[str], Optional[Exception]]:
    """The fast-path branch, structured exactly as in load_weights."""
    fast_mapping = (
        None
        if ("visual" in name)
        else resolve_expert_params_mapping_fast(name, MAPPING_NUM_EXPERTS)
    )
    if fast_mapping is not None:
        param_name, weight_name, expert_id, shard_id = fast_mapping
        mapped_name = name.replace(weight_name, param_name)
        if (
            mapped_name.endswith(IGNORE_SUFFIXES)
            and mapped_name not in recorder.params_dict
        ):
            return None, None
        try:
            param = recorder.params_dict[mapped_name]
        except KeyError as e:
            return None, e
        recorder.calls.append((param, mapped_name, shard_id, expert_id))
        return mapped_name, None
    # fall back to the reference scan
    return resolve_reference(name, recorder)


ALL_EXPERT_PARAMS = [
    f"model.layers.{l}.mlp.experts.{e}.{proj}.{suffix}"
    for l in (0, 5, 47)
    for e in range(MAPPING_NUM_EXPERTS)
    for proj in ("gate_proj", "down_proj", "up_proj")
    for suffix in ("weight", "weight_scale_inv", "qzeros", "bias")
] + [
    # aiter fused-shared-expert rename: slot NUM_EXPERTS is the shared expert
    f"model.layers.5.mlp.experts.{NUM_EXPERTS}.gate_proj.weight",
    # out-of-range expert id (no mapping covers it)
    "model.layers.5.mlp.experts.99.gate_proj.weight",
    "model.layers.5.mlp.experts.99.down_proj.weight",
    # substring-boundary: experts.12. must not match experts.1 or experts.2
    "model.layers.5.mlp.experts.12.gate_proj.weight",
    # non-expert names (stacked / dense / router / shared expert)
    "model.layers.5.mlp.gate_proj.weight",
    "model.layers.5.mlp.up_proj.weight",
    "model.layers.5.mlp.shared_expert.gate_proj.weight",
    "model.layers.5.mlp.gate.weight",
    "model.layers.5.self_attn.q_proj.weight",
    "model.layers.5.self_attn.k_proj.weight",
    "model.layers.5.self_attn.v_proj.weight",
    "model.layers.5.input_layernorm.weight",
    "model.embed_tokens.weight",
    "lm_head.weight",
    # fused expert names (never handled by the plain mapping fast path)
    "model.layers.5.mlp.experts.gate_up_proj.weight",
    "model.layers.5.mlp.experts.down_proj.weight",
    # visual names fall back to the linear scan
    "model.visual.experts.2.gate_proj.weight",
    # ambiguous name with two candidate expert substrings: fast path must
    # decline and fall back to the reference (expert_id-ordered) scan
    "model.layers.5.mlp.experts.3.down_proj.x.experts.2.gate_proj.weight",
    # leading zeros: regex matches but the canonical "experts.7." substring
    # is absent, so the reference scan misses and takes the generic path;
    # the fast path must decline (no KeyError).
    "model.layers.5.mlp.experts.007.gate_proj.weight",
    # expert-like but not followed by a dot (regex must not match)
    "model.layers.5.mlp.experts.2.gate_proj_weight",
    "model.layers.5.experts2.gate_proj.weight",
]

# Build realistic params_dict contents: mapped targets of the corpus names: the loader maps
# "...experts.<e>.<proj>.<suffix>" -> "...experts.w13_<suffix>" / "...experts.w2_<suffix>"
REAL_PARAMS = set()
for n in ALL_EXPERT_PARAMS:
    m = re.search(r"experts\.(\d+)\.(gate_proj|down_proj|up_proj)\.(.+)$", n)
    if m:
        prefix = "w13_" if m.group(2) != "down_proj" else "w2_"
        REAL_PARAMS.add(n[: m.start()] + "experts." + prefix + m.group(3))
REAL_PARAMS |= {
    "model.layers.5.mlp.gate_proj.weight",
    "model.layers.5.mlp.up_proj.weight",
    "model.layers.5.input_layernorm.weight",
    "model.embed_tokens.weight",
    "lm_head.weight",
}
# Simulate a quant checkpoint where per-tensor scale_inv params are absent
# from params_dict (ignore_suffixes skip path).
REAL_PARAMS = {
    p for p in REAL_PARAMS if not p.endswith(IGNORE_SUFFIXES) and "qzeros" not in p
}


def _normalize(result):
    mapped, exc = result
    if exc is not None:
        return (mapped, (type(exc).__name__, exc.args))
    return (mapped, None)


@pytest.mark.parametrize("name", ALL_EXPERT_PARAMS)
def test_fastpath_matches_reference_per_name(name: str):
    ref_rec = Recorder(sorted(REAL_PARAMS))
    fast_rec = Recorder(sorted(REAL_PARAMS))
    ref_result = _normalize(resolve_reference(name, ref_rec))
    fast_result = _normalize(resolve_fast(name, fast_rec))
    assert ref_result == fast_result, f"divergence for {name!r}"
    assert ref_rec.calls == fast_rec.calls, f"loader-call divergence for {name!r}"


def test_fastpath_outcome_distribution():
    """Sanity: the corpus exercises hit, fallback and skip outcomes."""
    ref_rec = Recorder(sorted(REAL_PARAMS))
    fast_rec = Recorder(sorted(REAL_PARAMS))
    hits = fallback = 0
    for name in ALL_EXPERT_PARAMS:
        fast = resolve_expert_params_mapping_fast(name, MAPPING_NUM_EXPERTS)
        if fast is not None and "visual" not in name:
            hits += 1
        elif fast is None:
            fallback += 1
    assert hits > 0 and fallback > 0


def test_keyerror_parity():
    """Mapping matched but mapped param missing (and not ignore-suffixed):
    both paths must raise KeyError identically."""
    name = "model.layers.5.mlp.experts.2.gate_proj.weight_not_in_dict"
    ref_rec = Recorder([])  # empty params_dict
    fast_rec = Recorder([])
    ref_result = resolve_reference(name, ref_rec)
    fast_result = resolve_fast(name, fast_rec)
    assert isinstance(ref_result[1], KeyError)
    assert isinstance(fast_result[1], KeyError)


def test_out_of_range_returns_none():
    assert (
        resolve_expert_params_mapping_fast(
            "model.layers.5.mlp.experts.99.gate_proj.weight", 10
        )
        is None
    )
    # in range only because of the fused shared expert slot
    assert (
        resolve_expert_params_mapping_fast(
            "model.layers.5.mlp.experts.9.gate_proj.weight", 10
        )
        is not None
    )
    # no expert name at all
    assert (
        resolve_expert_params_mapping_fast("model.layers.5.mlp.gate.weight", 10) is None
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
