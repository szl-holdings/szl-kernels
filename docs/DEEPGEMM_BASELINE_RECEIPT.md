# DeepGEMM-class measured baseline: the WATCH debt converted to a landed receipt

The FA4/TK portability reference names DeepGEMM the BASELINE-CLASS comparison
reference for GEMM and holds it at WATCH: a baseline becomes real only when a
measured receipt lands. This is that receipt, for the estate CPU class.

## What was measured

- Deterministic seeded float64 GEMM (LCG matrices, seed 5401), 64x64x64.
- Reference backend: naive triple-loop accumulation.
- Candidate specialization: tiled/blocked accumulation (tile 16) over the same
  math and the same inputs.
- Measured max_abs_error 1.42e-14 against the 1e-12 parity gate: correctness_parity_pass
  true, derived solely from the measured delta. No manufactured green: deltas beyond
  the sanity cap are refused outright, and a pass above tolerance fails closed on verify.
- Timing REPORTED (19.4 ms reference / 20.3 ms tiled on the authoring host), structurally
  unable to influence any verdict. Never speed-as-correctness.

## Receipt

- deepgemm_baseline/receipts/cpu-eager-20261201.json, sha256-chained over the whole
  canonical record, re-verifiable anywhere via strict_load_receipt.
- Shape conforms to frontier/kernel_witness_schema.json (szl.kernel-witness/v1,
  promotion HOLD): operator, source_revision, kernel_revision, dtype, shape,
  max_abs_error, correctness_parity_pass, compile_mode, hardware_fingerprint,
  receipt_sha256. The schema rule is verbatim law: a witness without max_abs_error and
  correctness_parity_pass cannot support an acceleration claim; this baseline makes none.

## Honest scope (verbatim from the receipt)

Measures a pure-Python GEMM primitive on one CPU host. It does not execute DeepGEMM
CUDA kernels, does not measure GPU performance, and claims no parity with frontier
hardware. GPU validation is a separate gated lane.

## Contract tests

tests/test_deepgemm_baseline.py: 21 tests, every rule negative-tested (determinism,
shape mismatch, bad tiles and seeds, tamper, replaced hash, missing required fields,
compile-mode closed set, manufactured pass above tolerance refused, duplicate JSON
keys, landed-receipt conformance to the repo's own witness schema, and the honest
scope text).