# SPDX-License-Identifier: Apache-2.0
# © 2026 SZL Holdings · Stephen P. Lutar · ORCID 0009-0001-0110-4173
"""Portability chain over recorded kernel receipt runs (FA4/TK lane).

Doctrine (inherits the kernel's honesty box):
- FAIL-CLOSED. Every structural doubt is a typed ChainError with a stable
  code, or an honest kernel refusal recorded verbatim; nothing is waived.
- PARITY IS COMPUTED, NEVER ASSERTED. A record carries no report parameter:
  the recorded report is produced by RUNNING the kernel
  (UnifiedReceiptChain.emit / checkpoint / verify) itself, and every
  verification re-runs the kernel and compares canonical bytes. Every
  outcome the kernel honestly produces is valid recorded evidence: a
  MEASURED run (any depth, including the honest empty run at depth 0) and
  every EMIT_REFUSED refusal (the kernel refuses non-object attrs at
  emit, and non-finite attrs fail closed at record-seal time) are all
  first-class; reproducing the same outcome is a parity PASS. No
  manufactured green — a refusal is recorded as exactly that refusal,
  never upgraded to a run.
- PROBE-FREE VERIFICATION. verify_receipts re-renders the bundle and
  re-runs the kernel in-package. No network, no clock, no environment probes
  gate the verdict. The chain is sealed with an honest UNSIGNED_HONEST
  signature (the kernel's own tier idiom: SHA3-256 integrity fingerprints,
  never signatures): this module never signs anything, and signature
  material other than UNSIGNED_HONEST fails closed.
- RUN-RELATIVE PATHS. Artifact paths are run-relative POSIX paths. Windows
  backslashes are normalized to "/", drive prefixes and absolute paths are
  refused, traversal components are refused. No Windows path ever enters
  canonical bytes.
- DETERMINISTIC PROJECTION. Receipts are recorded through the kernel's own
  deterministic projection {seq, kernel, op, attrs, prev, digest}; the
  un-hashed ts metadata (wall-clock, never authenticated time) is omitted
  so records replay identically offline.
- HONESTY BOUNDARY (inherited from the kernel): unanchored verification
  checks internal consistency, not complete history, authorship or
  execution; a parity-PASS receipt is NOT proof that any named kernel
  implementation executed, and NO receipt authorizes trust, admission, or
  promotion. production_admission stays NOT_EVALUATED by construction, and
  Λ (governance trust) stays Conjecture 1 — untouched by this module and by
  the kernel it replays. A recorded advisory gate pass is NEVER proven trust.
- wall_ms timings are REPORTED, never gating.
- HEADLESS BY CONSTRUCTION: this module records only JSON-able attrs and
  never fingerprints tensors, so it runs identically with or without torch
  (the kernel makes torch optional at import time). Disclosed deliberate
  difference from the szl-invariants pattern, which guards an optional
  crypto backend: the analog here is the kernel's optional-torch branch,
  which this module never reaches.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time

from ._chain import GENESIS, UnifiedReceiptChain

__all__ = [
    "CHAIN_KIND",
    "ChainError",
    "GENESIS",
    "LABELS_HONESTY",
    "LAMBDA_STATUS",
    "PRODUCTION_ADMISSION",
    "RUN_SCHEMA",
    "UNSIGNED_HONEST",
    "build_chain",
    "build_synth_rundir",
    "make_record",
    "normalize_relpath",
    "probe_engines",
    "probe_machine",
    "record_id",
    "replay_record",
    "run_report",
    "strict_load",
    "synth_fixture_set",
    "verify_receipts",
]

CHAIN_KIND = "szl-kernels/portability-chain/v1"
RUN_SCHEMA = "szl.receipt-run/v1"
PRODUCTION_ADMISSION = "NOT_EVALUATED"
LAMBDA_STATUS = "Conjecture 1 (open) — untouched by these kernels"
UNSIGNED_HONEST = (
    "UNSIGNED_HONEST: SHA3-256 integrity fingerprints, never signatures; "
    "this module never signs"
)

SYNTH_SPEC_FLAGS = (
    "clean_run",
    "emit_refused",
    "empty_run",
    "lambda_advisory",
    "multi_run",
)

LABELS_HONESTY = {
    "labels": {
        "recorded_report": "kernel-computed, embedded verbatim, never a parameter",
        "parity": "recomputed by re-running the kernel on every verify",
        "inputs": "sha256 over strict canonical record bytes, keyed by run-relative POSIX path",
        "self_hash": "sha256 over canonical chain bytes with self_hash blanked",
        "signature": "UNSIGNED_HONEST: this module never signs; anything else fails closed",
        "wall_ms": "reported, never gating",
        "production_admission": "NOT_EVALUATED; no receipt authorizes trust, admission, or promotion",
        "lambda_status": "Conjecture 1 (open) — untouched; no receipt proves or upgrades Λ",
    }
}


class ChainError(Exception):
    """Fail-closed structural error with a stable code."""


def _sha256_hex(data) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj) -> bytes:
    """The kernel's own canonical idiom: sorted keys, tight separators, utf-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _strict_canon(obj) -> bytes:
    """Canonical bytes refusing NaN/Infinity and non-JSON values."""
    try:
        json.dumps(obj, allow_nan=False)
    except ValueError as exc:
        raise ChainError("NONFINITE_REFUSED") from exc
    try:
        return canonical(obj)
    except TypeError as exc:
        raise ChainError("CANON_TYPE_REFUSED") from exc


def _bad_constant(name):
    raise ChainError("STRICT_LOAD_NONFINITE")


def strict_load(text):
    """JSON load refusing duplicate keys, NaN and Infinity. Fail-closed."""

    def _no_dupes(pairs):
        seen = set()
        for key, _ in pairs:
            if key in seen:
                raise ChainError("STRICT_LOAD_DUPLICATE_KEY")
            seen.add(key)
        return dict(pairs)

    if not isinstance(text, str):
        raise ChainError("STRICT_LOAD_MALFORMED")
    try:
        return json.loads(text, object_pairs_hook=_no_dupes, parse_constant=_bad_constant)
    except ChainError:
        raise
    except Exception as exc:
        raise ChainError("STRICT_LOAD_MALFORMED") from exc


def normalize_relpath(path) -> str:
    """Run-relative POSIX path; backslashes normalized, drives refused."""
    if not isinstance(path, str) or not path:
        raise ChainError("RELPATH_MALFORMED")
    if ":" in path:
        raise ChainError("RELPATH_DRIVE_PREFIX_REFUSED")
    if path.startswith("/") or path.startswith("\\"):
        raise ChainError("RELPATH_ABSOLUTE_REFUSED")
    norm = path.replace("\\", "/")
    if norm.startswith("/"):
        raise ChainError("RELPATH_ABSOLUTE_REFUSED")
    parts = norm.split("/")
    if ".." in parts:
        raise ChainError("RELPATH_TRAVERSAL_REFUSED")
    if any(part == "" for part in parts):
        raise ChainError("RELPATH_MALFORMED")
    return norm


def _validate_ops(value, where):
    if not isinstance(value, (list, tuple)):
        raise ChainError(where + ":OPS_MALFORMED")
    checked = []
    for entry in value:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            raise ChainError(where + ":OPS_ENTRY_MALFORMED")
        kernel, op, attrs = entry
        if not isinstance(kernel, str) or not isinstance(op, str):
            raise ChainError(where + ":OPS_ENTRY_MALFORMED")
        checked.append([kernel, op, attrs])
    return checked


def run_report(ops):
    """RUN the kernel over an op sequence and return its report verbatim.

    The report is whatever the kernel honestly produces: a MEASURED run
    (deterministic projection of the receipts, the atomic checkpoint, and
    the unanchored verify verdict) or an EMIT_REFUSED refusal recorded
    verbatim. Nothing is coerced, summarized, or upgraded.
    """
    chain = UnifiedReceiptChain()
    try:
        for kernel, op, attrs in ops:
            chain.emit(kernel, op, attrs)
    except (TypeError, ValueError) as exc:
        return {
            "schema": RUN_SCHEMA,
            "state": "EMIT_REFUSED",
            "error": type(exc).__name__,
            "detail": str(exc),
        }
    receipts = [
        {key: rec[key] for key in ("seq", "kernel", "op", "attrs", "prev", "digest")}
        for rec in chain.tail(chain.count())
    ]
    ok, depth, first_break = chain.verify()
    return {
        "schema": RUN_SCHEMA,
        "state": "MEASURED",
        "receipts": receipts,
        "checkpoint": chain.checkpoint(),
        "verify": {"ok": bool(ok), "depth": depth, "first_break": first_break},
    }


def _validate_record_shape(record, where):
    if not isinstance(record, dict):
        raise ChainError(where + ":RECORD_MALFORMED")
    for field in ("relpath", "ops", "recorded_report"):
        if field not in record:
            raise ChainError(where + ":RECORD_MISSING_FIELD:" + field)
    normalize_relpath(record["relpath"])
    _validate_ops(record["ops"], where)
    if not isinstance(record["recorded_report"], dict):
        raise ChainError(where + ":RECORD_REPORT_MALFORMED")


def make_record(relpath, ops):
    """Build a record by RUNNING the kernel. No report parameter."""
    rel = normalize_relpath(relpath)
    checked = _validate_ops(ops, "RECORD")
    return {
        "relpath": rel,
        "ops": checked,
        "recorded_report": run_report(checked),
    }


def record_id(record) -> str:
    """Deterministic record identity: sha256 over strict canonical bytes."""
    _validate_record_shape(record, "RECORD")
    return _sha256_hex(_strict_canon(record))


def replay_record(record):
    """Re-run the kernel in-package and COMPUTE parity. Never trusted."""
    _validate_record_shape(record, "REPLAY")
    replayed = run_report(record["ops"])
    parity = canonical(replayed) == canonical(record["recorded_report"])
    return {"relpath": record["relpath"], "parity": bool(parity), "replayed_report": replayed}


def _validate_spec(spec, where):
    if not isinstance(spec, dict):
        raise ChainError(where + ":SPEC_MALFORMED")
    for flag in SYNTH_SPEC_FLAGS:
        if flag not in spec:
            raise ChainError(where + ":SPEC_MISSING_FLAG:" + flag)
        if not isinstance(spec[flag], bool):
            raise ChainError(where + ":SPEC_FLAG_NOT_BOOL:" + flag)
    for key in spec:
        if key not in SYNTH_SPEC_FLAGS:
            raise ChainError(where + ":SPEC_UNKNOWN_FLAG:" + key)


def build_chain(records, spec, prev=GENESIS):
    """Seal records into an honest unsigned chain."""
    _validate_spec(spec, "BUILD")
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ChainError("BUILD:NO_RECORDS")
    if not isinstance(prev, str) or len(prev) != 64:
        raise ChainError("BUILD:PREV_MALFORMED")
    seen = set()
    inputs = {}
    checked = []
    for record in records:
        _validate_record_shape(record, "BUILD")
        rel = record["relpath"]
        if rel in seen:
            raise ChainError("BUILD:DUPLICATE_RELPATH:" + rel)
        seen.add(rel)
        checked.append(record)
        inputs[rel] = _sha256_hex(_strict_canon(record))
    chain = {
        "kind": CHAIN_KIND,
        "spec": spec,
        "inputs": inputs,
        "records": checked,
        "prev": prev,
        "signature": UNSIGNED_HONEST,
        "production_admission": PRODUCTION_ADMISSION,
        "lambda_status": LAMBDA_STATUS,
        "labels": LABELS_HONESTY["labels"],
        "self_hash": "",
    }
    chain["self_hash"] = _sha256_hex(_strict_canon(chain))
    return chain


def _hash_is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def verify_receipts(chain):
    """Fail-closed, probe-free verification: re-render bundle, re-run kernel."""
    t0 = time.monotonic()
    fail_reasons = []

    def verdict(decision):
        return {
            "decision": decision,
            "fail_reasons": fail_reasons,
            "n_audited": n_audited,
            "parity_pass": parity_pass,
            "wall_ms": reported_ms,
            "production_admission": PRODUCTION_ADMISSION,
            "lambda_status": LAMBDA_STATUS,
        }

    n_audited = 0
    parity_pass = 0
    reported_ms = None

    if not isinstance(chain, dict):
        raise ChainError("VERIFY:CHAIN_MALFORMED")
    if chain.get("kind") != CHAIN_KIND:
        raise ChainError("VERIFY:KIND_MISMATCH")
    if chain.get("signature") != UNSIGNED_HONEST:
        fail_reasons.append("SIGNATURE_NOT_UNSIGNED_HONEST")

    spec = chain.get("spec")
    inputs = chain.get("inputs")
    records = chain.get("records")
    prev = chain.get("prev")
    self_hash = chain.get("self_hash")

    spec_ok = True
    try:
        _validate_spec(spec, "VERIFY")
    except ChainError as exc:
        spec_ok = False
        fail_reasons.append(str(exc))
    if not _hash_is_hex64(prev or ""):
        fail_reasons.append("PREV_MALFORMED")
    if not _hash_is_hex64(self_hash or ""):
        fail_reasons.append("SELF_HASH_MALFORMED")

    recomputed = dict(chain) if isinstance(chain, dict) else {}
    if recomputed:
        recomputed["self_hash"] = ""
        try:
            expect = _sha256_hex(_strict_canon(recomputed))
        except ChainError as exc:
            expect = None
            fail_reasons.append("CHAIN_NONFINITE:" + str(exc))
        if expect is not None and self_hash != expect:
            fail_reasons.append("SELF_HASH_MISMATCH")

    if not isinstance(inputs, dict):
        fail_reasons.append("INPUTS_MALFORMED")
    if not isinstance(records, list) or not records:
        fail_reasons.append("RECORDS_MALFORMED")
        records = []

    seen = set()
    for index, record in enumerate(records):
        where = "VERIFY:RECORD[%d]" % index
        try:
            _validate_record_shape(record, where)
        except ChainError as exc:
            fail_reasons.append(str(exc))
            continue
        rel = record["relpath"]
        if rel in seen:
            fail_reasons.append(where + ":DUPLICATE_RELPATH")
            continue
        seen.add(rel)
        n_audited += 1
        try:
            rendered = _sha256_hex(_strict_canon(record))
        except ChainError as exc:
            fail_reasons.append(where + ":NONFINITE:" + str(exc))
            continue
        if not isinstance(inputs, dict) or inputs.get(rel) != rendered:
            fail_reasons.append(where + ":INPUT_HASH_MISMATCH")
            continue
        try:
            outcome = replay_record(record)
        except ChainError as exc:
            fail_reasons.append(where + ":REPLAY:" + str(exc))
            continue
        if outcome["parity"]:
            parity_pass += 1
        else:
            fail_reasons.append(where + ":PARITY_FAIL")

    if spec_ok and isinstance(inputs, dict) and seen:
        for rel in inputs:
            if rel not in seen:
                fail_reasons.append("VERIFY:INPUT_ORPHAN:" + str(rel))

    reported_ms = round((time.monotonic() - t0) * 1000.0, 3)
    decision = "VERIFIED" if not fail_reasons else "REJECTED"
    return verdict(decision)


def _demo_ops():
    return [
        ["governed_norm", "rms_norm", {"in_shape": [4, 64], "in_dtype": "float32", "eps": 1e-06, "out_digest": "1" * 64}],
        [
            "lambda_gate",
            "lambda_gate",
            {
                "score": 0.91,
                "threshold": 0.5,
                "passed": True,
                "k": 3,
                "advisory": True,
                "lambda_status": "Conjecture 1 (open) — advisory only, NOT proven trust",
            },
        ],
        ["energy_core", "measure_energy", {"label": "MEASURED", "joules": None, "source": "nvml"}],
    ]


def synth_fixture_set(spec):
    """Deterministic fixtures chosen by bool flags.

    Every fixture is fully offline and signature-free: the kernel's tier is
    SHA3-256 integrity fingerprints, never signatures, so reports replay
    identically in every environment. Honest EMIT_REFUSED refusals are valid
    recorded evidence — reproducing them is a parity PASS, never a
    manufactured green. The empty_run fixture records the kernel's honest
    zero-depth run (checkpoint head GENESIS, verify ok) verbatim.
    """
    _validate_spec(spec, "SYNTH")
    fixtures = []
    if spec["clean_run"]:
        fixtures.append(("clean", _demo_ops()))
    if spec["emit_refused"]:
        fixtures.append(("refused", [["energy_core", "measure_energy", "attrs-not-an-object"]]))
    if spec["empty_run"]:
        fixtures.append(("empty", []))
    if spec["lambda_advisory"]:
        fixtures.append(
            (
                "lambda",
                [
                    [
                        "lambda_gate",
                        "lambda_gate",
                        {
                            "score": 0.9,
                            "threshold": 0.5,
                            "passed": True,
                            "k": 3,
                            "advisory": True,
                            "lambda_status": "Conjecture 1 (open) — advisory only, NOT proven trust",
                        },
                    ]
                ],
            )
        )
    if spec["multi_run"]:
        fixtures.append(("clean-run2", _demo_ops()))
    if not fixtures:
        raise ChainError("SYNTH:NO_FIXTURES_SELECTED")
    return fixtures


def build_synth_rundir(root, spec):
    """Render fixture files under root/runs/<name>/ and return records.

    Returns (records, relpaths). Each fixture's op sequence is rendered as
    strict canonical bytes (the same bytes the record embeds), so replay
    never depends on the filesystem.
    """
    fixtures = synth_fixture_set(spec)
    if not isinstance(root, str) or not root:
        raise ChainError("SYNTH:ROOT_MALFORMED")
    records = []
    relpaths = []
    for name, ops in fixtures:
        rel_ops = "runs/%s/ops.json" % name
        path_ops = os.path.join(root, rel_ops.replace("/", os.sep))
        os.makedirs(os.path.dirname(path_ops), exist_ok=True)
        with open(path_ops, "wb") as handle:
            handle.write(_strict_canon(ops))
        relpaths.append(rel_ops)
        records.append(make_record("runs/%s/receipt.json" % name, ops))
    return records, relpaths


def probe_engines():
    """MEASURE the kernel's own deterministic controls c1-c10.

    Probes are measurements, not assertions of quality: each control
    reports ok honestly. Every probe is offline and never fingerprints a
    tensor, so the set replays identically in every environment.
    """
    probes = []

    def measure(pid, fn):
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001 - probe must never crash the bundle
            ok, detail = False, "EXC:" + type(exc).__name__
        probes.append({"probe": pid, "ok": bool(ok), "detail": str(detail)})

    def _fresh_chain():
        chain = UnifiedReceiptChain()
        for kernel, op, attrs in _demo_ops():
            chain.emit(kernel, op, attrs)
        return chain

    def _c1():
        one = [r["digest"] for r in _fresh_chain().tail(3)]
        two = [r["digest"] for r in _fresh_chain().tail(3)]
        return one == two and len(one) == 3, "emit_determinism"

    def _c2():
        rec = _fresh_chain().tail(3)[0]
        body = {key: rec[key] for key in ("seq", "kernel", "op", "attrs", "prev")}
        expect = UnifiedReceiptChain._digest_body(body)
        return rec["digest"] == expect, "sha3_digest_idiom"

    def _c3():
        return _fresh_chain().tail(3)[0]["prev"] == GENESIS, "genesis_linked"

    def _c4():
        recs = _fresh_chain().tail(3)
        linked = all(recs[i]["prev"] == recs[i - 1]["digest"] for i in (1, 2))
        return linked, "prev_linking"

    def _c5():
        blob = _fresh_chain().to_json()
        tampered = json.loads(blob)
        tampered[0]["attrs"]["eps"] = 9e-06
        ok, depth, first_break = UnifiedReceiptChain.verify_json(
            json.dumps(tampered, sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
        return ok is False and depth == 3 and first_break == 0, "tampered_receipt_fails_closed"

    def _c6():
        chain = _fresh_chain()
        ckpt = chain.checkpoint()
        ok, depth, first_break = chain.verify(
            expected_head=ckpt["head"], expected_depth=ckpt["depth"]
        )
        bad_ok = chain.verify(expected_head="f" * 64, expected_depth=ckpt["depth"])[0]
        return ok is True and depth == 3 and bad_ok is False, "checkpoint_binding"

    def _c7():
        chain = UnifiedReceiptChain()
        try:
            chain.emit("energy_core", "measure_energy", {"joules": float("inf")})
        except ValueError:
            return True, "nonfinite_attrs_refused_at_emit"
        return False, "nonfinite_accepted"

    def _c8():
        chain = _fresh_chain()
        before = chain.tail(3)
        before[0]["digest"] = "0" * 64
        after = chain.tail(3)
        head = chain.head()
        return (
            after[0]["digest"] != "0" * 64
            and head == after[-1]["digest"]
            and chain.count() == 3
        ), "snapshots_detached"

    def _c9():
        rec = UnifiedReceiptChain().emit_lambda(0.9, 0.5, True, 3)
        attrs = rec["attrs"]
        advisory = attrs["advisory"] is True
        stamped = "Conjecture 1" in attrs["lambda_status"]
        return advisory and stamped, "lambda_advisory_never_proven_trust"

    def _c10():
        chain = UnifiedReceiptChain()
        ok, depth, first_break = chain.verify()
        ckpt = chain.checkpoint()
        return (
            GENESIS == "0" * 64
            and ckpt["schema"] == "szl.receipt-checkpoint/v1"
            and ok is True
            and depth == 0
            and first_break == -1
            and ckpt["depth"] == 0
            and ckpt["head"] == GENESIS
            and re.fullmatch(r"[0-9a-f]{64}", _fresh_chain().head()) is not None
        ), "kernel_surface_complete"

    measure("c1_emit_determinism", _c1)
    measure("c2_sha3_digest_idiom", _c2)
    measure("c3_genesis_linked", _c3)
    measure("c4_prev_linking", _c4)
    measure("c5_tampered_receipt_fails_closed", _c5)
    measure("c6_checkpoint_binding", _c6)
    measure("c7_nonfinite_attrs_refused", _c7)
    measure("c8_snapshots_detached", _c8)
    measure("c9_lambda_advisory_honesty", _c9)
    measure("c10_kernel_surface_complete", _c10)

    return {
        "probes": probes,
        "n_total": len(probes),
        "n_ok": sum(1 for p in probes if p["ok"]),
        "all_ok": all(p["ok"] for p in probes),
    }


def probe_machine():
    """Machine facts, number-or-UNAVAILABLE. Reported, never gating."""
    cpu = os.cpu_count()
    if isinstance(cpu, int) and cpu > 0:
        cpu_report = cpu
    else:
        cpu_report = "UNAVAILABLE"
    ram_report = "UNAVAILABLE"  # no stdlib RAM probe; honest unavailable
    return {"cpu": cpu_report, "ram": ram_report}
