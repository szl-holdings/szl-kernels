#!/usr/bin/env python3
"""Same-device CUDA baseline for governed_cosine_topk on the frozen P6 cat-03 cases.

Runs the blocked float32 candidate and the unblocked float64 cosine top-k
baseline on the SAME CUDA device, using the frozen inputs from
frontier/p6_cat03/frozen_cases.json (digest-checked before scoring).
Correctness parity only. No timing, no speedup, no superiority claim.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "torch-ext"))
sys.path.insert(0, str(ROOT / "frontier"))
import p6_cat03_harness as H  # noqa: E402


def cuda_baseline(query, documents, k):
    q = query.reshape(-1, query.shape[-1]).double()
    d = documents.double()
    q = q / torch.linalg.vector_norm(q, dim=1, keepdim=True)
    norm = torch.linalg.vector_norm(d, dim=1, keepdim=True)
    d = d / torch.where(norm == 0, torch.ones_like(norm), norm)
    all_scores = (q @ d.T).clamp(-1, 1)
    idx = torch.argsort(all_scores, dim=1, descending=True, stable=True)[:, :k]
    return idx, torch.gather(all_scores, 1, idx).float()


def main() -> int:
    if not torch.cuda.is_available():
        print(json.dumps({"status": "NOT_RUN", "reason": "torch.cuda.is_available() is false"}))
        return 3
    prereg = H.load_json(H.PREREG)
    errs = H.check_freeze(prereg)
    spec = H.load_json(H.CASES)
    mat, gen_errs = H.materialize_cases(torch, spec)
    errs += gen_errs
    if errs:
        print(json.dumps({"status": "FAIL_CLOSED", "errors": errs}, indent=2))
        return 2
    import socket

    host_observed = socket.gethostname()
    if host_observed != "forever-home":
        print(json.dumps({"status": "NOT_RUN", "reason": f"host {host_observed!r} is not forever-home"}))
        return 3
    # Candidate code is imported only after the freeze and digest checks pass.
    from szl_kernels import UnifiedReceiptChain, governed_cosine_topk

    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(dev)
    if "RTX PRO 6000 Blackwell" not in gpu_name:
        print(json.dumps({"status": "NOT_RUN", "reason": f"GPU {gpu_name!r} is not the forever-home RTX PRO 6000 Blackwell"}))
        return 3
    free_b, total_b = torch.cuda.mem_get_info(dev)
    out = {
        "record": "p6.cat03.cuda_same_device_baseline/v1",
        "kernel": "governed_cosine_topk",
        "candidate_implementation": "pytorch_float32_blocked_reference",
        "baseline": "unblocked float64 cosine top-k on the same CUDA device, stable sort, ascending document index tie break",
        "host_observed": host_observed,
        "host_identity": "self-reported by socket.gethostname(); not independently attested",
        "gpu_name": gpu_name,
        "compute_capability": list(torch.cuda.get_device_capability(dev)),
        "torch_version": str(torch.__version__),
        "torch_cuda_version": str(torch.version.cuda),
        "cuda_tf32_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "gpu_memory_free_gib_before": round(free_b / 2**30, 3),
        "gpu_memory_total_gib": round(total_b / 2**30, 3),
        "frozen_cases_sha256": H.sha256_file(H.CASES),
        "retrieval_py_sha256": H.sha256_file(ROOT / "torch-ext/szl_kernels/retrieval.py"),
        "tolerance": {"atol": H.COSINE_ATOL, "rtol": H.COSINE_RTOL, "index_match": "exact", "repeats": H.REPEATS},
        "performance": "NOT_RUN",
        "superiority_claimed": False,
        "claim_gate": "PARITY_ONLY",
        "cases": [],
    }
    all_pass = True
    for case_id in ("cosine-random-b3-n37-d13-k7", "cosine-ties-and-zero-documents"):
        cs = mat["spec"][case_id]
        payload = mat["generated"][case_id]
        q_cpu = torch.tensor(payload["query"], dtype=torch.float32)
        d_cpu = torch.tensor(payload["documents"], dtype=torch.float32)
        k = int(cs["k"])
        cpu_base_idx, cpu_base_scores = H.cosine_baseline(torch, q_cpu, d_cpu, k)
        q = q_cpu.to(dev)
        d = d_cpu.to(dev)
        b_idx, b_scores = cuda_baseline(q, d, k)
        torch.cuda.synchronize()
        arms = []
        for br in cs["block_rows"]:
            first = None
            repeats_equal = True
            for _ in range(H.REPEATS):
                cur = governed_cosine_topk(UnifiedReceiptChain(), q, d, k=k, block_rows=int(br))
                torch.cuda.synchronize()
                if first is None:
                    first = cur
                elif not (torch.equal(cur["indices"], first["indices"]) and torch.equal(cur["scores"], first["scores"])):
                    repeats_equal = False
            idx_eq = bool(torch.equal(first["indices"], b_idx))
            ok, max_abs = H._close(torch, first["scores"], b_scores, H.COSINE_ATOL, H.COSINE_RTOL)
            exp_ok = True
            if "expected_indices" in cs:
                exp_ok = first["indices"].cpu().tolist() == cs["expected_indices"] and first["scores"].cpu().tolist() == cs["expected_scores"]
            cpu_cand = governed_cosine_topk(UnifiedReceiptChain(), q_cpu, d_cpu, k=k, block_rows=int(br))
            cross_idx = bool(torch.equal(first["indices"].cpu(), cpu_cand["indices"]))
            _, cross_max = H._close(torch, first["scores"].cpu(), cpu_cand["scores"], H.COSINE_ATOL, H.COSINE_RTOL)
            passed = idx_eq and ok and repeats_equal and exp_ok
            all_pass = all_pass and passed
            arms.append({
                "block_rows": int(br),
                "indices": first["indices"].cpu().tolist(),
                "scores": first["scores"].cpu().tolist(),
                "indices_match_same_device_cuda_baseline": idx_eq,
                "scores_within_tolerance": ok,
                "max_abs_score_error_vs_cuda_baseline": max_abs,
                "deterministic_repeats": repeats_equal,
                "expected_tie_order_match": exp_ok,
                "candidate_device": str(first["indices"].device),
                "baseline_device": str(b_idx.device),
                "cuda_vs_cpu_candidate_indices_equal": cross_idx,
                "cuda_vs_cpu_candidate_max_abs_score_diff": cross_max,
                "passed": passed,
            })
        out["cases"].append({
            "id": case_id,
            "k": k,
            "cuda_baseline_indices": b_idx.cpu().tolist(),
            "cuda_baseline_scores": b_scores.cpu().tolist(),
            "cpu_baseline_indices": cpu_base_idx.tolist(),
            "cuda_baseline_indices_equal_cpu_baseline_indices": bool(torch.equal(b_idx.cpu(), cpu_base_idx)),
            "arms": arms,
            "passed": all(a["passed"] for a in arms),
        })
    out["passed"] = all_pass
    out["cuda_same_device_baseline"] = "MEASURED_PASS" if all_pass else "MEASURED_FAIL"
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
