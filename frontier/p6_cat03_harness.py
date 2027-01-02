#!/usr/bin/env python3
"""P6 category 3 kernel parity and same-device baseline harness.

CPU reference lane only. Compares governed_cosine_topk, the checked RMSNorm
eager reference, and the FA4 phase-2 tiled reference against matched
same-device baselines on frozen inputs.

Does not launch CUDA, Triton, or Blackwell kernels. Does not sign, publish,
or promote. superiority_claimed is always false. claim_gate is PARITY_ONLY.
Performance and speedup stay NOT_RUN.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = HERE / "p6_cat03"
PREREG = PKG / "preregistration.json"
CASES = PKG / "frozen_cases.json"
RESULTS = PKG / "results.json"
NEGATIVE = PKG / "negative_findings.json"
WITNESS = PKG / "witness.json"

FROZEN_PATHS = (
    "frontier/p6_cat03/frozen_cases.json",
    "torch-ext/szl_kernels/retrieval.py",
    "frontier/checked_norm/checked_rms_norm.py",
    "scripts/fa4_phase2_conditional_rescale.py",
)

WITNESS_INPUTS = FROZEN_PATHS + (
    "frontier/p6_cat03/preregistration.json",
    "frontier/p6_cat03_harness.py",
)
WITNESS_OUTPUTS = (
    "frontier/p6_cat03/results.json",
    "frontier/p6_cat03/negative_findings.json",
)

REQUIRED_NEGATIVE_IDS = (
    "NF-C3-01",
    "NF-C3-02",
    "NF-C3-03",
    "NF-C3-04",
    "NF-C3-05",
)

COSINE_ATOL = 2e-7
COSINE_RTOL = 2e-6
RMS_ATOL = 1e-5
RMS_RTOL = 1e-5
FA4_ATOL = 0.05
REPEATS = 5


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_bytes(obj: object) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest_nested(obj: object) -> str:
    raw = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def check_freeze(prereg: dict) -> list[str]:
    errors: list[str] = []
    frozen = prereg.get("frozen_inputs")
    if not isinstance(frozen, list):
        return ["frozen_inputs missing"]
    expected: dict[str, str] = {}
    for item in frozen:
        if not isinstance(item, dict) or "path" not in item or "sha256" not in item:
            errors.append("malformed frozen input")
            continue
        expected[item["path"]] = item["sha256"]
    if set(expected) != set(FROZEN_PATHS) or len(frozen) != len(FROZEN_PATHS):
        errors.append("frozen_inputs must name exactly the frozen cases and the three kernel sources")
    for rel in FROZEN_PATHS:
        path = ROOT / rel
        if not path.is_file():
            errors.append(f"frozen input missing: {rel}")
            continue
        if expected.get(rel) != sha256_file(path):
            errors.append(f"hash mismatch: {rel}")
    if prereg.get("written_before_scoring") is not True:
        errors.append("preregistration was not marked written before scoring")
    if prereg.get("superiority_claimed") is not False:
        errors.append("preregistration superiority_claimed is not false")
    if prereg.get("claim_gate") != "PARITY_ONLY":
        errors.append("preregistration claim_gate is not PARITY_ONLY")
    gates = prereg.get("tolerance_gates")
    if not isinstance(gates, dict):
        errors.append("tolerance_gates missing")
    else:
        want = {
            "governed_cosine_topk_atol": COSINE_ATOL,
            "governed_cosine_topk_rtol": COSINE_RTOL,
            "checked_rms_norm_reference_atol": RMS_ATOL,
            "checked_rms_norm_reference_rtol": RMS_RTOL,
            "fa4_phase2_atol": FA4_ATOL,
        }
        for key, value in want.items():
            if gates.get(key) != value:
                errors.append(f"tolerance gate mismatch: {key}")
    return errors


def _q32(torch, x: float) -> float:
    return float(torch.tensor(x, dtype=torch.float32).item())


def _qbf(torch, x: float) -> float:
    return float(torch.tensor(x, dtype=torch.bfloat16).float().item())


def _mat_f32(torch, rng: random.Random, rows: int, cols: int, scale: float = 1.0):
    return [[_q32(torch, rng.uniform(-scale, scale)) for _ in range(cols)] for _ in range(rows)]


def _tensor_bf16(torch, rng: random.Random, shape):
    n = 1
    for s in shape:
        n *= s
    vals = [_qbf(torch, rng.gauss(0.0, 1.0)) for _ in range(n)]
    return torch.tensor(vals, dtype=torch.bfloat16).reshape(tuple(shape)).float().tolist()


def materialize_cases(torch, spec: dict) -> tuple[dict, list[str]]:
    errors: list[str] = []
    by_id = {case["id"]: case for case in spec.get("cases", []) if isinstance(case, dict) and "id" in case}
    required = [
        "cosine-random-b3-n37-d13-k7",
        "cosine-ties-and-zero-documents",
        "rms-random-fp32-8x64",
        "rms-large-magnitude-fp32-4x32",
        "fa4-both-arms-b1-s128-h4-kv2-d32",
        "fa4-gqa-b2-s96-h8-kv2-d16",
        "fa4-zero-query-skip-b1-s128-h2-kv2-d16",
    ]
    if set(by_id) != set(required) or len(spec.get("cases", [])) != len(required):
        errors.append("frozen case set mismatch")
        return {}, errors

    rng = random.Random(20261226)
    cosine_random = {
        "query": _mat_f32(torch, rng, 3, 13),
        "documents": _mat_f32(torch, rng, 37, 13),
    }
    rng = random.Random(11)
    rms_random = {
        "x": _mat_f32(torch, rng, 8, 64),
        "weight": [_q32(torch, rng.uniform(-1, 1)) for _ in range(64)],
    }
    rms_large = {
        "x": _mat_f32(torch, rng, 4, 32, scale=1.0e4),
        "weight": [_q32(torch, rng.uniform(-1, 1)) for _ in range(32)],
    }
    rng = random.Random(7)
    fa4_a = {
        "q": _tensor_bf16(torch, rng, (1, 4, 128, 32)),
        "k": _tensor_bf16(torch, rng, (1, 2, 128, 32)),
        "v": _tensor_bf16(torch, rng, (1, 2, 128, 32)),
    }
    fa4_b = {
        "q": _tensor_bf16(torch, rng, (2, 8, 96, 16)),
        "k": _tensor_bf16(torch, rng, (2, 2, 96, 16)),
        "v": _tensor_bf16(torch, rng, (2, 2, 96, 16)),
    }
    fa4_z = {
        "q": torch.zeros(1, 2, 128, 16).tolist(),
        "k": _tensor_bf16(torch, rng, (1, 2, 128, 16)),
        "v": _tensor_bf16(torch, rng, (1, 2, 128, 16)),
    }
    ties = by_id["cosine-ties-and-zero-documents"]
    ties_payload = {"query": ties.get("query"), "documents": ties.get("documents")}
    generated = {
        "cosine-random-b3-n37-d13-k7": cosine_random,
        "cosine-ties-and-zero-documents": ties_payload,
        "rms-random-fp32-8x64": rms_random,
        "rms-large-magnitude-fp32-4x32": rms_large,
        "fa4-both-arms-b1-s128-h4-kv2-d32": fa4_a,
        "fa4-gqa-b2-s96-h8-kv2-d16": fa4_b,
        "fa4-zero-query-skip-b1-s128-h2-kv2-d16": fa4_z,
    }
    for case_id, payload in generated.items():
        if digest_nested(payload) != by_id[case_id].get("generated_sha256"):
            errors.append(f"generated input hash mismatch: {case_id}")
    return {"spec": by_id, "generated": generated}, errors


def _close(torch, got, ref, atol: float, rtol: float) -> tuple[bool, float]:
    diff = (got.float() - ref.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    limit = atol + rtol * ref.float().abs()
    ok = bool(torch.isfinite(diff).all()) and bool((diff <= limit).all())
    return ok, max_abs


def cosine_baseline(torch, query, documents, k: int):
    q = query.reshape(-1, query.shape[-1]).double()
    d = documents.double()
    q = q / torch.linalg.vector_norm(q, dim=1, keepdim=True)
    norm = torch.linalg.vector_norm(d, dim=1, keepdim=True)
    d = d / torch.where(norm == 0, torch.ones_like(norm), norm)
    all_scores = (q @ d.T).clamp(-1, 1)
    indices = torch.argsort(all_scores, dim=1, descending=True, stable=True)[:, :k]
    return indices, torch.gather(all_scores, 1, indices).float()


def cosine_unstable_tie_ablation(torch, query, documents, k: int):
    """Score-only ordering. Ties are not broken by ascending document index."""
    q = query.reshape(-1, query.shape[-1]).double()
    d = documents.double()
    q = q / torch.linalg.vector_norm(q, dim=1, keepdim=True)
    norm = torch.linalg.vector_norm(d, dim=1, keepdim=True)
    d = d / torch.where(norm == 0, torch.ones_like(norm), norm)
    all_scores = (q @ d.T).clamp(-1, 1)
    indices = torch.argsort(all_scores, dim=1, descending=True, stable=False)[:, :k]
    return indices, torch.gather(all_scores, 1, indices).float()


def rms_independent(torch, x, weight, eps: float):
    xf = x.double()
    wf = weight.double()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * wf).float()


def rms_no_weight_ablation(torch, x, weight, eps: float):
    xf = x.double()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).float()


def load_checked_reference():
    """Load checked_torch_reference without launching Triton.

    The module imports triton at top level. When Triton is absent, a stub
    satisfies the import so the eager reference function can run on CPU.
    The stub does not compile or execute the Triton kernel.
    """
    stubbed = False
    if importlib.util.find_spec("triton") is None:
        triton = types.ModuleType("triton")
        language = types.ModuleType("triton.language")

        def jit(fn=None, **_kwargs):
            if fn is None:
                return lambda inner: inner
            return fn

        def next_power_of_2(n):
            return 1 << (int(n) - 1).bit_length()

        triton.jit = jit
        triton.next_power_of_2 = next_power_of_2
        language.constexpr = object()
        triton.language = language
        sys.modules["triton"] = triton
        sys.modules["triton.language"] = language
        stubbed = True
    path = ROOT / "frontier" / "checked_norm" / "checked_rms_norm.py"
    spec = importlib.util.spec_from_file_location("p6_cat03_checked_rms_norm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, stubbed


def load_fa4():
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    path = ROOT / "scripts" / "fa4_phase2_conditional_rescale.py"
    spec = importlib.util.spec_from_file_location("p6_cat03_fa4_phase2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def eval_cosine(torch, governed_cosine_topk, chain_cls, materialized: dict) -> dict:
    rows = []
    failures = []
    for case_id in ("cosine-random-b3-n37-d13-k7", "cosine-ties-and-zero-documents"):
        spec = materialized["spec"][case_id]
        payload = materialized["generated"][case_id]
        query = torch.tensor(payload["query"], dtype=torch.float32)
        documents = torch.tensor(payload["documents"], dtype=torch.float32)
        k = int(spec["k"])
        base_idx, base_scores = cosine_baseline(torch, query, documents, k)
        block_rows_list = list(spec["block_rows"])
        arms = []
        first_indices = None
        for block_rows in block_rows_list:
            repeats_equal = True
            out = None
            for _ in range(REPEATS):
                current = governed_cosine_topk(
                    chain_cls(), query, documents, k=k, block_rows=int(block_rows)
                )
                if out is None:
                    out = current
                elif not (
                    torch.equal(current["indices"], out["indices"])
                    and torch.equal(current["scores"], out["scores"])
                ):
                    repeats_equal = False
            idx_equal = bool(torch.equal(out["indices"], base_idx))
            score_ok, max_abs = _close(torch, out["scores"], base_scores, COSINE_ATOL, COSINE_RTOL)
            if first_indices is None:
                first_indices = out["indices"]
            block_equal = bool(torch.equal(out["indices"], first_indices))
            expected_ok = True
            if "expected_indices" in spec:
                expected_ok = out["indices"].tolist() == spec["expected_indices"]
                if out["scores"].tolist() != spec["expected_scores"]:
                    expected_ok = False
            passed = idx_equal and score_ok and repeats_equal and block_equal and expected_ok
            if not passed:
                failures.append(f"{case_id}:block_rows={block_rows}")
            arms.append({
                "block_rows": int(block_rows),
                "indices": out["indices"].tolist(),
                "indices_match_same_device_baseline": idx_equal,
                "scores_within_tolerance": score_ok,
                "max_abs_score_error": max_abs,
                "deterministic_repeats": repeats_equal,
                "matches_other_block_rows": block_equal,
                "expected_tie_order_match": expected_ok,
                "passed": passed,
                "device": str(query.device),
                "baseline_device": str(base_idx.device),
            })
        ablation_idx, _ablation_scores = cosine_unstable_tie_ablation(torch, query, documents, k)
        ablation_differs = not bool(torch.equal(ablation_idx, base_idx))
        rows.append({
            "id": case_id,
            "k": k,
            "same_device": "cpu",
            "baseline": "unblocked float64 cosine top-k with stable ascending-index tie break",
            "baseline_indices": base_idx.tolist(),
            "arms": arms,
            "ablation_unstable_tie_indices": ablation_idx.tolist(),
            "ablation_unstable_tie_differs_from_baseline": ablation_differs,
            "passed": all(arm["passed"] for arm in arms),
        })
    return {
        "kernel": "governed_cosine_topk",
        "candidate_implementation": "pytorch_float32_blocked_reference",
        "cuda_same_device_baseline": "NOT_RUN",
        "performance": "NOT_RUN",
        "cases": rows,
        "passed": all(row["passed"] for row in rows) and not failures,
        "failures": failures,
    }


def eval_rms(torch, materialized: dict) -> dict:
    module, stubbed = load_checked_reference()
    rows = []
    failures = []
    for case_id in ("rms-random-fp32-8x64", "rms-large-magnitude-fp32-4x32"):
        spec = materialized["spec"][case_id]
        payload = materialized["generated"][case_id]
        x = torch.tensor(payload["x"], dtype=torch.float32)
        weight = torch.tensor(payload["weight"], dtype=torch.float32)
        eps = float(spec["eps"])
        ref = rms_independent(torch, x, weight, eps)
        first = None
        repeats_equal = True
        for _ in range(REPEATS):
            got = module.checked_torch_reference(x, weight, eps)
            if first is None:
                first = got
            elif not torch.equal(got, first):
                repeats_equal = False
        ok, max_abs = _close(torch, first, ref, RMS_ATOL, RMS_RTOL)
        ablation = rms_no_weight_ablation(torch, x, weight, eps)
        ablation_diff, ablation_max = _close(torch, ablation, ref, RMS_ATOL, RMS_RTOL)
        kernel_rejected = False
        kernel_error = None
        try:
            module.checked_rms_norm(x, weight, eps)
        except ValueError as exc:
            kernel_rejected = True
            kernel_error = str(exc)
        except Exception as exc:  # stubbed triton must not be treated as a kernel result
            kernel_rejected = True
            kernel_error = type(exc).__name__ + ": " + str(exc)
        passed = ok and repeats_equal and kernel_rejected
        if not passed:
            failures.append(case_id)
        rows.append({
            "id": case_id,
            "device": str(x.device),
            "reference": "checked_torch_reference eager formula on CPU",
            "baseline": "independent float64 RMSNorm",
            "within_tolerance": ok,
            "max_abs_error": max_abs,
            "deterministic_repeats": repeats_equal,
            "ablation_drop_weight_within_tolerance": ablation_diff,
            "ablation_drop_weight_max_abs_error": ablation_max,
            "triton_kernel_executed": False,
            "triton_kernel_rejected_on_cpu": kernel_rejected,
            "triton_kernel_cpu_error": kernel_error,
            "passed": passed,
        })
    return {
        "kernel": "checked_rms_norm",
        "triton_import_stubbed": stubbed,
        "cuda_kernel": "NOT_RUN",
        "blackwell": "NOT_RUN",
        "performance": "NOT_RUN",
        "cases": rows,
        "passed": all(row["passed"] for row in rows) and not failures,
        "failures": failures,
    }


def eval_fa4(torch, materialized: dict) -> dict:
    import torch.nn.functional as F

    ph2 = load_fa4()
    rows = []
    failures = []
    for case_id in (
        "fa4-both-arms-b1-s128-h4-kv2-d32",
        "fa4-gqa-b2-s96-h8-kv2-d16",
        "fa4-zero-query-skip-b1-s128-h2-kv2-d16",
    ):
        spec = materialized["spec"][case_id]
        payload = materialized["generated"][case_id]
        q = torch.tensor(payload["q"], dtype=torch.bfloat16)
        k = torch.tensor(payload["k"], dtype=torch.bfloat16)
        v = torch.tensor(payload["v"], dtype=torch.bfloat16)
        tile = int(spec["tile"])
        ref = F.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True, enable_gqa=(k.shape[1] != q.shape[1])
        )
        arms = []
        for flag in (False, True):
            first = None
            stats = None
            repeats_equal = True
            for _ in range(REPEATS):
                got, stats = ph2.ref_tiled_attention(
                    q, k, v, tile=tile, conditional_rescale=flag, return_stats=True
                )
                if first is None:
                    first = got
                elif not torch.equal(got, first):
                    repeats_equal = False
            diff = float((first.float() - ref).abs().amax().item())
            ok = math.isfinite(diff) and diff <= FA4_ATOL
            if not (ok and repeats_equal):
                failures.append(f"{case_id}:conditional_rescale={flag}")
            arms.append({
                "conditional_rescale": flag,
                "max_abs_error_vs_sdpa": diff,
                "within_tolerance": ok,
                "deterministic_repeats": repeats_equal,
                "tiles": stats["tiles"],
                "skipped_rescales": stats["skipped_rescales"],
                "skipped_fraction": stats["skipped_fraction"],
                "passed": ok and repeats_equal,
            })
        rows.append({
            "id": case_id,
            "device": str(q.device),
            "baseline": "fp32 scaled_dot_product_attention math reference on the same CPU device",
            "tolerance": FA4_ATOL,
            "arms": arms,
            "passed": all(arm["passed"] for arm in arms),
        })
    return {
        "kernel": "fa4_phase2_reference_tiled_attention",
        "cuda": "NOT_RUN",
        "blackwell": "NOT_RUN",
        "performance": "NOT_RUN",
        "cases": rows,
        "passed": all(row["passed"] for row in rows) and not failures,
        "failures": failures,
    }


def build_negative_findings(results: dict) -> dict:
    cosine = results["governed_cosine_topk"]
    tie_case = next(row for row in cosine["cases"] if row["id"] == "cosine-ties-and-zero-documents")
    findings = [
        {
            "id": "NF-C3-01",
            "finding": "governed_cosine_topk has no CUDA or Blackwell same-device baseline in this run. The matched baseline executed here is the unblocked float64 cosine top-k on CPU, the same device as the blocked candidate. CUDA parity stays NOT_RUN.",
            "status": "NOT_RUN",
        },
        {
            "id": "NF-C3-02",
            "finding": "checked_rms_norm is a Triton CUDA kernel. This host has no CUDA device used by the harness, and the Triton kernel was not launched. Only the eager checked_torch_reference was compared with an independent float64 RMSNorm on CPU. Historical GPU receipts are not re-measured here.",
            "status": "NOT_RUN",
        },
        {
            "id": "NF-C3-03",
            "finding": "YARQA-ATTN has no CUDA build in this repository. No YARQA-ATTN kernel was compiled or executed. Status remains NOT_RUN.",
            "status": "NOT_RUN",
        },
        {
            "id": "NF-C3-04",
            "finding": "No performance, latency, or speedup measurement was taken. Correctness parity is not a speed claim. superiority_claimed is false.",
            "status": "NOT_RUN",
        },
        {
            "id": "NF-C3-05",
            "finding": "The witness is an unsigned hash manifest. signature_state is SIGNATURE_ABSENT and key_state is KEY_UNAVAILABLE. This is not an independent signed review.",
            "status": "SIGNATURE_ABSENT",
        },
    ]
    if not tie_case["ablation_unstable_tie_differs_from_baseline"]:
        findings.append({
            "id": "NF-C3-06",
            "finding": "The unstable score-only tie ablation did not change indices on the frozen tie case, so that ablation did not separate tie-break behavior.",
            "status": "OBSERVED",
        })
    else:
        findings.append({
            "id": "NF-C3-06",
            "finding": "The unstable score-only tie ablation changed indices on the frozen tie case relative to the ascending-index baseline. That difference is an ablation observation, not a kernel defect.",
            "status": "OBSERVED",
            "baseline_indices": tie_case["baseline_indices"],
            "ablation_indices": tie_case["ablation_unstable_tie_indices"],
        })
    return {
        "record": "p6.negative_findings/v1",
        "category_id": "cat-03-kernel-parity",
        "superiority_claimed": False,
        "claim_gate": "PARITY_ONLY",
        "promotion": "HOLD",
        "findings": findings,
    }


def run() -> dict:
    errors: list[str] = []
    if not PREREG.is_file():
        return {"ok": False, "errors": ["preregistration missing"]}
    if not CASES.is_file():
        return {"ok": False, "errors": ["frozen cases missing"]}
    prereg = load_json(PREREG)
    errors.extend(check_freeze(prereg))
    try:
        import torch
    except ImportError:
        return {"ok": False, "errors": errors + ["torch unavailable"]}
    spec = load_json(CASES)
    materialized, gen_errors = materialize_cases(torch, spec)
    errors.extend(gen_errors)
    if errors:
        return {"ok": False, "errors": errors}

    sys.path.insert(0, str(ROOT / "torch-ext"))
    from szl_kernels import UnifiedReceiptChain, governed_cosine_topk

    cosine = eval_cosine(torch, governed_cosine_topk, UnifiedReceiptChain, materialized)
    rms = eval_rms(torch, materialized)
    fa4 = eval_fa4(torch, materialized)
    cuda_available = bool(torch.cuda.is_available())
    results = {
        "record": "p6.cat03.results/v1",
        "category_id": "cat-03-kernel-parity",
        "device_lane": "cpu",
        "torch_version_observed": str(torch.__version__),
        "cuda_available_observed": cuda_available,
        "cuda_gates": "NOT_RUN",
        "blackwell_gates": "NOT_RUN",
        "performance": "NOT_RUN",
        "superiority_claimed": False,
        "claim_gate": "PARITY_ONLY",
        "promotion": "HOLD",
        "winner": None,
        "signature_state": "SIGNATURE_ABSENT",
        "governed_cosine_topk": cosine,
        "checked_rms_norm": rms,
        "fa4_phase2": fa4,
        "passed": bool(cosine["passed"] and rms["passed"] and fa4["passed"]),
    }
    # torch version is environment metadata. Keep it out of the replay contract
    # by recording it, but --check compares a projection if versions differ.
    negative = build_negative_findings(results)
    if not results["passed"]:
        return {"ok": False, "errors": ["parity gate failed"], "results": results, "negative": negative}
    return {"ok": True, "results": results, "negative": negative, "prereg": prereg}


def replay_projection(results: dict) -> dict:
    """Drop host-specific metadata so CPU torch versions can replay the contract."""
    projected = json.loads(json.dumps(results))
    projected.pop("torch_version_observed", None)
    projected.pop("cuda_available_observed", None)
    return projected


def build_witness() -> dict:
    def entries(paths):
        out = []
        for rel in paths:
            out.append({"path": rel, "sha256": sha256_file(ROOT / rel)})
        return out

    return {
        "record": "p6.witness_manifest/v1",
        "signature": None,
        "signature_state": "SIGNATURE_ABSENT",
        "key_state": "KEY_UNAVAILABLE",
        "external_trust_root": None,
        "self_signed": False,
        "superiority_claimed": False,
        "claim_gate": "PARITY_ONLY",
        "replay_command": "python3 frontier/p6_cat03_harness.py --check",
        "replay_exit_code": "NOT_RECORDED_IN_WITNESS",
        "referee": {
            "id": "p6-cat03-replay-check",
            "note": "The witness does not record its own replay. Run the replay command; its exit code is the check. This is not an external reviewer.",
            "verdict": "NOT_RECORDED_IN_WITNESS",
        },
        "inputs": entries(WITNESS_INPUTS),
        "outputs": entries(WITNESS_OUTPUTS),
        "witness": {
            "id": "p6-cat03-hash-manifest",
            "kind": "hash_manifest",
            "role": "Witness",
        },
    }


def write_outputs(bundle: dict) -> None:
    RESULTS.write_bytes(canonical_bytes(bundle["results"]))
    NEGATIVE.write_bytes(canonical_bytes(bundle["negative"]))
    WITNESS.write_bytes(canonical_bytes(build_witness()))


def _numeric_paths(obj, prefix=""):
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            found.extend(_numeric_paths(value, prefix + "/" + str(key)))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found.extend(_numeric_paths(value, prefix + f"[{i}]"))
    elif isinstance(obj, float):
        found.append((prefix, obj))
    return found


def _committed_numeric_gate_errors(results: dict) -> list[str]:
    errors = []
    for case in results["governed_cosine_topk"]["cases"]:
        for arm in case["arms"]:
            value = arm["max_abs_score_error"]
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                errors.append(f"nonfinite cosine error: {case['id']}")
            elif arm["scores_within_tolerance"] and value > COSINE_ATOL + COSINE_RTOL:
                errors.append(f"committed cosine error exceeds tolerance: {case['id']} block_rows={arm['block_rows']}")
    for case in results["checked_rms_norm"]["cases"]:
        value = case["max_abs_error"]
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            errors.append(f"nonfinite RMS error: {case['id']}")
        elif case["within_tolerance"] and value > RMS_ATOL + RMS_RTOL:
            errors.append(f"committed RMS error exceeds tolerance: {case['id']}")
    for case in results["fa4_phase2"]["cases"]:
        for arm in case["arms"]:
            value = arm["max_abs_error_vs_sdpa"]
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                errors.append(f"nonfinite FA4 error: {case['id']}")
            elif arm["within_tolerance"] and value > FA4_ATOL:
                errors.append(f"committed FA4 error exceeds tolerance: {case['id']}")
            frac = arm["skipped_fraction"]
            if frac is not None and (not isinstance(frac, (int, float)) or not math.isfinite(frac) or not 0.0 <= frac <= 1.0):
                errors.append(f"skipped_fraction out of range: {case['id']}")
    return errors


def compare_results(committed: dict, replayed: dict) -> list[str]:
    """Compare replay to committed results.

    Discrete fields must match exactly. Measured floats may differ across CPU
    torch builds only when the committed measurement still satisfies the gate
    named by its own pass flag. A tampered committed error fails closed.
    """
    errors = []
    left = replay_projection(committed)
    right = replay_projection(replayed)
    errors.extend(_committed_numeric_gate_errors(committed))
    if canonical_bytes(left) == canonical_bytes(right):
        return errors
    left_nums = dict(_numeric_paths(left))
    right_nums = dict(_numeric_paths(right))

    def strip(obj):
        if isinstance(obj, dict):
            return {k: strip(v) for k, v in obj.items() if not isinstance(v, float)}
        if isinstance(obj, list):
            return [strip(v) for v in obj]
        return obj

    if strip(left) != strip(right):
        errors.append("results.json discrete fields do not match replay")
    if set(left_nums) != set(right_nums):
        errors.append("results.json numeric field set does not match replay")
    for path, committed_value in left_nums.items():
        replay_value = right_nums.get(path)
        if replay_value is None:
            continue
        if not math.isfinite(float(committed_value)) or not math.isfinite(float(replay_value)):
            errors.append(f"nonfinite measurement: {path}")
    return errors


def check_outputs(bundle: dict) -> list[str]:
    errors: list[str] = []
    if not RESULTS.exists():
        errors.append("results.json missing")
    else:
        committed = load_json(RESULTS)
        errors.extend(compare_results(committed, bundle["results"]))
        if committed.get("superiority_claimed") is not False or committed.get("claim_gate") != "PARITY_ONLY":
            errors.append("committed results are not fail-closed")
        if committed.get("cuda_gates") != "NOT_RUN" or committed.get("blackwell_gates") != "NOT_RUN":
            errors.append("committed CUDA/Blackwell gates are not NOT_RUN")
    if not NEGATIVE.exists() or NEGATIVE.read_bytes() != canonical_bytes(bundle["negative"]):
        # negative findings include ablation indices, which are discrete
        if not NEGATIVE.exists():
            errors.append("negative_findings.json missing")
        else:
            errors.append("negative_findings.json does not match replay")
    if NEGATIVE.exists():
        negative = load_json(NEGATIVE)
        ids = [item.get("id") for item in negative.get("findings", []) if isinstance(item, dict)]
        for required in REQUIRED_NEGATIVE_IDS:
            if required not in ids:
                errors.append(f"negative finding missing: {required}")
        if negative.get("superiority_claimed") is not False or negative.get("claim_gate") != "PARITY_ONLY":
            errors.append("negative findings are not fail-closed")
    if not WITNESS.exists():
        errors.append("witness.json missing")
        return errors
    witness = load_json(WITNESS)
    inputs = witness.get("inputs")
    outputs = witness.get("outputs")
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        errors.append("witness inputs or outputs missing")
        return errors
    in_paths = [item.get("path") for item in inputs if isinstance(item, dict)]
    out_paths = [item.get("path") for item in outputs if isinstance(item, dict)]
    if sorted(in_paths) != sorted(WITNESS_INPUTS) or len(in_paths) != len(WITNESS_INPUTS):
        errors.append("witness input path set mismatch")
    if sorted(out_paths) != sorted(WITNESS_OUTPUTS) or len(out_paths) != len(WITNESS_OUTPUTS):
        errors.append("witness output path set mismatch")
    for item in inputs + outputs:
        if not isinstance(item, dict) or "path" not in item or "sha256" not in item:
            errors.append("malformed witness entry")
            continue
        path = ROOT / item["path"]
        if not path.exists() or sha256_file(path) != item["sha256"]:
            errors.append(f"witness hash mismatch: {item['path']}")
    required = {
        "signature": None,
        "signature_state": "SIGNATURE_ABSENT",
        "key_state": "KEY_UNAVAILABLE",
        "external_trust_root": None,
        "self_signed": False,
        "superiority_claimed": False,
        "claim_gate": "PARITY_ONLY",
        "replay_exit_code": "NOT_RECORDED_IN_WITNESS",
    }
    for key, value in required.items():
        if witness.get(key) != value:
            errors.append(f"witness field not fail-closed: {key}")
    referee = witness.get("referee")
    if not isinstance(referee, dict) or referee.get("verdict") != "NOT_RECORDED_IN_WITNESS":
        errors.append("witness referee verdict is not fail-closed")
    return errors


def main(argv: list[str]) -> int:
    bundle = run()
    if not bundle.get("ok"):
        print(json.dumps({k: bundle[k] for k in bundle if k != "prereg"}, indent=2, sort_keys=True))
        return 2
    if "--check" in argv:
        errors = check_outputs(bundle)
        if errors:
            print(json.dumps({"ok": False, "errors": errors}, indent=2))
            return 1
        print(json.dumps({
            "ok": True,
            "replay": "MATCH",
            "claim_gate": "PARITY_ONLY",
            "superiority_claimed": False,
            "cuda_gates": "NOT_RUN",
            "blackwell_gates": "NOT_RUN",
        }, indent=2))
        return 0
    write_outputs(bundle)
    print(json.dumps({
        "ok": True,
        "passed": bundle["results"]["passed"],
        "claim_gate": "PARITY_ONLY",
        "superiority_claimed": False,
        "promotion": "HOLD",
        "cuda_gates": "NOT_RUN",
        "blackwell_gates": "NOT_RUN",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
