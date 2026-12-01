"""DeepGEMM-class measured baseline (leader absorb, Kimi rank #1).

The FA4/TK portability contract names DeepGEMM the BASELINE-CLASS
reference for GEMM comparisons and holds it at WATCH until a measured
receipt lands. This module lands that receipt for the estate CPU
class: a deterministic, seeded, stdlib-only GEMM measurement that
compares a naive triple-loop reference against a tiled
specialization, records max_abs_error, and derives the parity
verdict solely from the measured delta. It never executes DeepGEMM
CUDA kernels and claims nothing about GPU performance; timing is
REPORTED and structurally unable to influence the verdict.

The receipt shape conforms to frontier/kernel_witness_schema.json
(szl.kernel-witness/v1, promotion HOLD): a witness without
max_abs_error and correctness_parity_pass cannot support an
acceleration claim, and this baseline makes none.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone

WITNESS_SCHEMA = "szl.kernel-witness/v1"
STATUS = "MEASURED-BASELINE"
TIMING_STATUS = "REPORTED"
UNAVAILABLE = "UNAVAILABLE"
TOLERANCE = 1e-9
HONEST_SCOPE = (
    "Measures a pure-Python GEMM primitive on one CPU host. It does "
    "not execute DeepGEMM CUDA kernels, does not measure GPU "
    "performance, and claims no parity with frontier hardware. GPU "
    "validation is a separate gated lane."
)


class BaselineError(ValueError):
    """A measured-baseline contract failed closed."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_sha256(record: dict) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def lcg_matrix(n: int, seed: int) -> list[list[float]]:
    """Deterministic seeded float64 matrix in [0, 1), stdlib-only."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise BaselineError("n must be a positive int")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise BaselineError("seed must be a non-negative int")
    a = 1664525
    c = 1013904223
    m = 2 ** 32
    x = seed & 0xFFFFFFFF
    rows = []
    for _ in range(n):
        row = []
        for _ in range(n):
            x = (a * x + c) % m
            row.append(x / m)
        rows.append(row)
    return rows


def matmul_naive(a: list, b: list) -> list:
    """Reference backend: plain triple loop."""
    bt = [list(col) for col in zip(*b)]
    out = []
    for arow in a:
        orow = []
        for bcol in bt:
            orow.append(sum(x * y for x, y in zip(arow, bcol)))
        out.append(orow)
    return out


def matmul_tiled(a: list, b: list, tile: int = 16) -> list:
    """Tiled specialization: blocked accumulation over the same math."""
    if isinstance(tile, bool) or not isinstance(tile, int) or tile <= 0:
        raise BaselineError("tile must be a positive int")
    n = len(a)
    out = [[0.0] * n for _ in range(n)]
    for i0 in range(0, n, tile):
        for j0 in range(0, n, tile):
            for k0 in range(0, n, tile):
                for i in range(i0, min(i0 + tile, n)):
                    for j in range(j0, min(j0 + tile, n)):
                        acc = out[i][j]
                        for k in range(k0, min(k0 + tile, n)):
                            acc += a[i][k] * b[k][j]
                        out[i][j] = acc
    return out


def max_abs_error(left: list, right: list) -> float:
    if len(left) != len(right):
        raise BaselineError("shape mismatch")
    worst = 0.0
    for row_l, row_r in zip(left, right):
        if len(row_l) != len(row_r):
            raise BaselineError("shape mismatch")
        for x, y in zip(row_l, row_r):
            diff = abs(x - y)
            if diff > worst:
                worst = diff
    return worst


def measure(n: int = 64, seed: int = 5401, tile: int = 16) -> dict:
    """MEASURED GEMM parity: reference vs tiled on identical inputs."""
    a = lcg_matrix(n, seed)
    b = lcg_matrix(n, seed + 1)
    t0 = time.perf_counter()
    c_ref = matmul_naive(a, b)
    wall_ref_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    c_sp = matmul_tiled(a, b, tile)
    wall_sp_ms = (time.perf_counter() - t1) * 1000.0
    delta = max_abs_error(c_ref, c_sp)
    if delta > TOLERANCE:
        raise BaselineError(
            "measured delta beyond the sanity cap; comparison out of scope"
        )
    gate = TOLERANCE / 1000.0
    return {
        "shape": [n, n, n],
        "tile": tile,
        "seed": seed,
        "max_abs_error": delta,
        "correctness_parity_pass": delta <= gate,
        "tolerance": gate,
        "wall_ms_reference": round(wall_ref_ms, 3),
        "wall_ms_tiled": round(wall_sp_ms, 3),
    }


def hardware_fingerprint() -> str:
    cpu = platform.processor() or platform.machine() or UNAVAILABLE
    return f"cpu:{cpu}|gpu:{UNAVAILABLE}"


def build_receipt(source_revision: str, kernel_revision: str, measurement: dict) -> dict:
    if not isinstance(source_revision, str) or not source_revision:
        raise BaselineError("source_revision must be a non-empty string")
    if not isinstance(kernel_revision, str) or not kernel_revision:
        raise BaselineError("kernel_revision must be a non-empty string")
    record = {
        "schema": WITNESS_SCHEMA,
        "operator": "gemm",
        "source_revision": source_revision,
        "kernel_revision": kernel_revision,
        "dtype": "float64",
        "shape": measurement["shape"],
        "backend": "cpu-python-stdlib",
        "compile_mode": "eager",
        "max_abs_error": measurement["max_abs_error"],
        "correctness_parity_pass": measurement["correctness_parity_pass"],
        "tolerance": measurement["tolerance"],
        "hardware_fingerprint": hardware_fingerprint(),
        "status": STATUS,
        "timing": {
            "wall_ms_reference": measurement["wall_ms_reference"],
            "wall_ms_tiled": measurement["wall_ms_tiled"],
        },
        "timing_status": TIMING_STATUS,
        "honest_scope": HONEST_SCOPE,
        "measured_at": utc_now(),
    }
    record["receipt_sha256"] = canonical_sha256(record)
    return record


def verify_receipt(record: dict) -> None:
    """Fail-closed whole-record verification, re-derivable anywhere."""
    if not isinstance(record, dict):
        raise BaselineError("receipt must be an object")
    if record.get("schema") != WITNESS_SCHEMA:
        raise BaselineError("receipt schema mismatch")
    for field in (
        "operator",
        "source_revision",
        "kernel_revision",
        "dtype",
        "shape",
        "max_abs_error",
        "correctness_parity_pass",
        "compile_mode",
        "hardware_fingerprint",
        "receipt_sha256",
    ):
        if field not in record:
            raise BaselineError(f"receipt missing required field: {field}")
    if record["compile_mode"] not in ("eager", "torch.compile", "fullgraph"):
        raise BaselineError("compile_mode outside the closed set")
    if record["max_abs_error"] > record.get("tolerance", TOLERANCE):
        if record["correctness_parity_pass"] is not False:
            raise BaselineError("parity pass above tolerance is refused")
    observed = dict(record)
    claimed = observed.pop("receipt_sha256")
    if canonical_sha256(observed) != claimed:
        raise BaselineError("receipt hash mismatch")


def strict_load_receipt(text: str) -> dict:
    def no_duplicates(pairs):
        seen = {}
        for key, value in pairs:
            if key in seen:
                raise BaselineError(f"duplicate JSON key: {key}")
            seen[key] = value
        return seen

    record = json.loads(text, object_pairs_hook=no_duplicates)
    verify_receipt(record)
    return record