# SPDX-License-Identifier: Apache-2.0
# © 2026 SZL Holdings · Stephen P. Lutar · ORCID 0009-0001-0110-4173
"""Portability chain over retained UnifiedReceiptChain exports (FA4/TK lane).

Doctrine (inherits the kernel's own honesty boundary from _chain.py):
- FAIL-CLOSED. Every structural doubt is a typed ChainError with a stable
  code, or an honestly recorded kernel verdict; nothing is waived.
- PARITY IS COMPUTED, NEVER ASSERTED. A record carries no verdict parameter:
  the recorded verdict is produced by RUNNING the kernel
  (UnifiedReceiptChain.verify_json) itself, and every verification re-runs
  the kernel and compares canonical bytes. Every verdict the kernel
  honestly emits is valid recorded evidence: (True, depth, -1) AND every
  (False, depth, first_break) are all first-class; reproducing the same
  verdict is a parity PASS. No manufactured green.
- THE KERNEL'S OWN LIMIT IS RECORDED, NEVER UPGRADED. Unanchored
  verification proves internal consistency only: a fully recomputed
  (rehashed) replacement export still verifies True unanchored. That limit
  is the kernel's, disclosed in its own docstrings, and this module records
  it verbatim. Extent binding needs a separately retained checkpoint
  (expected_head + expected_depth); a checkpoint bundled only beside the
  export cannot prevent coordinated replacement of both. No receipt in this
  chain authorizes trust, admission, promotion, authorship or execution.
- PROBE-FREE VERIFICATION. verify_receipts re-runs the kernel in-package.
  No network, no clock, no environment probes gate the verdict. The chain
  is sealed with an honest UNSIGNED_HONEST signature (the suite's own
  unsigned tier idiom — receipt digests are SHA3-256 integrity fingerprints,
  NOT signatures): this module never signs anything, and signature material
  other than UNSIGNED_HONEST fails closed.
- RUN-RELATIVE PATHS. Artifact paths are run-relative POSIX paths. Windows
  backslashes are normalized to "/", drive prefixes and absolute paths are
  refused, traversal components are refused. No Windows path ever enters
  canonical bytes.
- HONESTY BOUNDARY: production_admission stays NOT_EVALUATED by
  construction, and Λ (governance trust) stays Conjecture 1 (open) —
  advisory only, NEVER proven trust — untouched by this module and by the
  kernel it replays.
- wall_ms timings are REPORTED, never gating.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from ._chain import GENESIS as KERNEL_GENESIS
from ._chain import UnifiedReceiptChain

__all__ = [
    "CHAIN_KIND",
    "ChainError",
    "GENESIS",
    "LABELS_HONESTY",
    "LAMBDA_STATUS",
    "PRODUCTION_ADMISSION",
    "UNSIGNED_HONEST",
    "build_chain",
    "build_synth_rundir",
    "make_record",
    "normalize_relpath",
    "probe_engines",
    "probe_machine",
    "record_id",
    "replay_record",
    "run_verdict",
    "strict_load",
    "synth_fixture_set",
    "verify_receipts",
]

CHAIN_KIND = "szl-kernels/portability-chain/v1"
GENESIS = KERNEL_GENESIS
PRODUCTION_ADMISSION = "NOT_EVALUATED"
LAMBDA_STATUS = (
    "Conjecture 1 (open) — advisory only, NEVER proven trust; "
    "untouched by this module and by the kernel it replays"
)
UNSIGNED_HONEST = "UNSIGNED_HONEST"

SYNTH_SPEC_FLAGS = (
    "clean_chain",
    "tamper_receipt",
    "rehash_replacement",
    "unanchored_rehash_limit",
    "truncated_prefix",
    "empty_genesis",
    "multi_run",
)

RECORD_FIELDS = ("relpath", "chain_json", "checkpoint", "recorded_verdict", "anchored")
VERDICT_FIELDS = ("ok", "depth", "first_break")

LABELS_HONESTY = {
    "labels": {
        "recorded_verdict": "kernel-computed (verify_json tuple), embedded verbatim, never a parameter",
        "parity": "recomputed by re-running the kernel on every verify",
        "anchored": "True only with a separately retained checkpoint binding expected extent",
        "unanchored_limit": (
            "unanchored verification proves internal consistency only — the "
            "kernel's own disclosed limit, recorded verbatim, never upgraded"
        ),
        "inputs": "sha256 over strict canonical record bytes, keyed by run-relative POSIX path",
        "self_hash": "sha256 over canonical chain bytes with self_hash blanked",
        "signature": "UNSIGNED_HONEST: this module never signs; anything else fails closed",
        "wall_ms": "reported, never gating",
        "production_admission": "NOT_EVALUATED; no receipt authorizes trust, admission, or promotion",
        "lambda_status": "Conjecture 1 (open) — untouched; no verdict proves or upgrades Λ",
    }
}


class ChainError(Exception):
    """Fail-closed structural error with a stable code."""


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _kernel_canon(obj: Any) -> bytes:
    """Canonical bytes in the kernel's own idiom (sorted, compact, no NaN).

    Mirrors UnifiedReceiptChain._digest_body's json.dumps parameters exactly;
    the receipt digests themselves are ALWAYS the kernel's. The refusal of
    non-finite numbers is what allows a chain to seal only attestable JSON.
    """
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _strict_canon(obj: Any) -> bytes:
    """Validate finite-JSON-ability, then render canonical bytes."""
    try:
        json.dumps(obj, allow_nan=False)
    except ValueError as exc:
        raise ChainError("NONFINITE_REFUSED") from exc
    try:
        return _kernel_canon(obj)
    except TypeError as exc:
        raise ChainError("CANON_TYPE_REFUSED") from exc


def _bad_constant(name: str) -> Any:
    raise ChainError("STRICT_LOAD_NONFINITE")


def strict_load(text: Any) -> Any:
    """JSON load refusing duplicate keys, NaN and Infinity. Fail-closed."""

    def _no_dupes(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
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


def normalize_relpath(path: Any) -> str:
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


def _hex64(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _validate_checkpoint(value: Any, where: str) -> Optional[Dict[str, Any]]:
    """Mirror the kernel's checkpoint contract before calling it.

    The kernel documents checkpoint argument errors as programmer errors
    ("checkpoint requires a full lowercase head and nonnegative depth",
    genesis pairing). This module surfaces them as typed ChainErrors so a
    malformed checkpoint can never silently degrade to an unanchored run.
    """
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"depth", "head"}:
        raise ChainError(where + ":CHECKPOINT_MALFORMED")
    depth = value["depth"]
    head = value["head"]
    if type(depth) is not int or depth < 0:
        raise ChainError(where + ":CHECKPOINT_DEPTH_MALFORMED")
    if not _hex64(head):
        raise ChainError(where + ":CHECKPOINT_HEAD_MALFORMED")
    if (depth == 0) != (head == KERNEL_GENESIS):
        raise ChainError(where + ":CHECKPOINT_GENESIS_PAIRING")
    return {"depth": depth, "head": head}


def run_verdict(chain_json: Any, checkpoint: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """RUN the kernel and return its verdict as a plain JSON-safe dict.

    The verdict is the kernel's own verify_json tuple (ok, depth,
    first_break) projected verbatim; nothing is coerced, summarized, or
    upgraded. checkpoint=None means unanchored (internal consistency only);
    a checkpoint binds the expected extent via expected_head/expected_depth.
    """
    if not isinstance(chain_json, str):
        raise ChainError("VERDICT:CHAIN_JSON_MALFORMED")
    checked = _validate_checkpoint(checkpoint, "VERDICT")
    try:
        if checked is None:
            ok, depth, first_break = UnifiedReceiptChain.verify_json(chain_json)
        else:
            ok, depth, first_break = UnifiedReceiptChain.verify_json(
                chain_json,
                expected_head=checked["head"],
                expected_depth=checked["depth"],
            )
    except ValueError as exc:
        raise ChainError("KERNEL_CHECKPOINT_REFUSED") from exc
    return {"ok": bool(ok), "depth": int(depth), "first_break": int(first_break)}


def _validate_record_shape(record: Any, where: str) -> None:
    if not isinstance(record, dict):
        raise ChainError(where + ":RECORD_MALFORMED")
    for field in RECORD_FIELDS:
        if field not in record:
            raise ChainError(where + ":RECORD_MISSING_FIELD:" + field)
    normalize_relpath(record["relpath"])
    if not isinstance(record["chain_json"], str):
        raise ChainError(where + ":RECORD_CHAIN_JSON_MALFORMED")
    _validate_checkpoint(record["checkpoint"], where)
    anchored = record["anchored"]
    if not isinstance(anchored, bool):
        raise ChainError(where + ":RECORD_ANCHOR_MALFORMED")
    if anchored != (record["checkpoint"] is not None):
        raise ChainError(where + ":RECORD_ANCHOR_MISMATCH")
    verdict = record["recorded_verdict"]
    if not isinstance(verdict, dict) or set(verdict) != set(VERDICT_FIELDS):
        raise ChainError(where + ":RECORD_VERDICT_MALFORMED")
    if not isinstance(verdict["ok"], bool):
        raise ChainError(where + ":RECORD_VERDICT_OK_MALFORMED")
    if type(verdict["depth"]) is not int or verdict["depth"] < 0:
        raise ChainError(where + ":RECORD_VERDICT_DEPTH_MALFORMED")
    if type(verdict["first_break"]) is not int:
        raise ChainError(where + ":RECORD_VERDICT_BREAK_MALFORMED")


def make_record(
    relpath: str,
    chain_json: str,
    checkpoint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a record by RUNNING the kernel. No verdict parameter."""
    rel = normalize_relpath(relpath)
    checked = _validate_checkpoint(checkpoint, "RECORD")
    verdict = run_verdict(chain_json, checked)
    return {
        "relpath": rel,
        "chain_json": chain_json,
        "checkpoint": (dict(checked) if checked is not None else None),
        "recorded_verdict": verdict,
        "anchored": checked is not None,
    }


def record_id(record: Dict[str, Any]) -> str:
    """Deterministic record identity: sha256 over strict canonical bytes."""
    _validate_record_shape(record, "RECORD")
    return _sha256_hex(_strict_canon(record))


def replay_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Re-run the kernel in-package and COMPUTE parity. Never trusted."""
    _validate_record_shape(record, "REPLAY")
    replayed = run_verdict(record["chain_json"], record["checkpoint"])
    parity = _kernel_canon(replayed) == _kernel_canon(record["recorded_verdict"])
    return {
        "relpath": record["relpath"],
        "parity": bool(parity),
        "replayed_verdict": replayed,
    }


def _validate_spec(spec: Any, where: str) -> None:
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


def build_chain(
    records: List[Dict[str, Any]],
    spec: Dict[str, bool],
    prev: str = GENESIS,
) -> Dict[str, Any]:
    """Seal records into an honest unsigned chain."""
    _validate_spec(spec, "BUILD")
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ChainError("BUILD:NO_RECORDS")
    if not isinstance(prev, str) or not _hex64(prev):
        raise ChainError("BUILD:PREV_MALFORMED")
    seen = set()
    inputs: Dict[str, str] = {}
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


def verify_receipts(chain: Any) -> Dict[str, Any]:
    """Fail-closed, probe-free verification: re-render bundle, re-run kernel."""
    t0 = time.monotonic()
    fail_reasons: List[str] = []

    n_audited = 0
    parity_pass = 0
    reported_ms: Any = None

    def verdict(decision: str) -> Dict[str, Any]:
        return {
            "decision": decision,
            "fail_reasons": fail_reasons,
            "n_audited": n_audited,
            "parity_pass": parity_pass,
            "wall_ms": reported_ms,
            "production_admission": PRODUCTION_ADMISSION,
            "lambda_status": LAMBDA_STATUS,
        }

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
    if not _hex64(prev or ""):
        fail_reasons.append("PREV_MALFORMED")
    if not _hex64(self_hash or ""):
        fail_reasons.append("SELF_HASH_MALFORMED")

    recomputed = dict(chain)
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


# --- deterministic synthetic receipts (kernel public API only) -------------


def _fixture_out_digest(index: int) -> str:
    return hashlib.sha3_256(("lap102-fixture-%d" % index).encode("utf-8")).hexdigest()


_SUITE_OPS = (
    ("governed_norm", "rms_norm"),
    ("lambda_gate", "lambda_gate"),
    ("energy_core", "measure_energy"),
)


def _demo_chain(markers: Tuple[int, ...]) -> UnifiedReceiptChain:
    """Deterministic multi-kernel chain built with the kernel's own emit."""
    chain = UnifiedReceiptChain()
    for index, marker in enumerate(markers):
        kernel, op = _SUITE_OPS[index % 3]
        chain.emit(
            kernel,
            op,
            {
                "marker": int(marker),
                "eps": 0.000001,
                "in_shape": [4, 64],
                "out_digest": _fixture_out_digest(index),
            },
        )
    return chain


def _strip_ts(blob: str) -> str:
    """Drop the unhashed ts metadata and re-render canonical export bytes.

    ts stays outside the hashed body by kernel design, so removing it
    preserves every digest and the verifiability of the export; it makes
    the fixtures byte-deterministic across runs.
    """
    records = json.loads(blob)
    for record in records:
        record.pop("ts", None)
    return json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _clean_export(markers: Tuple[int, ...] = (0, 1, 2)):
    chain = _demo_chain(markers)
    export = _strip_ts(chain.to_json())
    ck = chain.checkpoint()
    return export, {"depth": ck["depth"], "head": ck["head"]}


def _replaced_export() -> str:
    """Internally-consistent chain with receipt 0's attrs mutated + rehashed.

    Built with the kernel's own emit (public API): every digest is real,
    every prev-link is real. Unanchored verify_json returns True for it —
    the kernel's own disclosed limit — and only a retained checkpoint of
    the original export catches the replacement.
    """
    chain = UnifiedReceiptChain()
    for index in range(3):
        kernel, op = _SUITE_OPS[index % 3]
        attrs = {
            "marker": 99 if index == 0 else index,
            "eps": 0.000001,
            "in_shape": [4, 64],
            "out_digest": _fixture_out_digest(index),
        }
        chain.emit(kernel, op, attrs)
    return _strip_ts(chain.to_json())


def synth_fixture_set(spec: Dict[str, bool]) -> List[Tuple[str, str, Optional[Dict[str, Any]]]]:
    """Deterministic fixtures chosen by bool flags.

    Every fixture is offline and crypto-free (SHA3-256 is stdlib): verdicts
    replay identically in every environment. Honest False verdicts (tamper
    digest mismatch, rehash replacement caught by checkpoint binding,
    truncated-prefix extent boundary) are valid recorded evidence —
    reproducing them is a parity PASS, never a manufactured green. The
    unanchored_rehash_limit fixture records the kernel's own disclosed
    limit verbatim (replacement verifies True unanchored), never upgraded
    to a replacement-detection claim.
    """
    _validate_spec(spec, "SYNTH")
    fixtures: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []
    if spec["clean_chain"]:
        export, checkpoint = _clean_export()
        fixtures.append(("clean", export, checkpoint))
    if spec["tamper_receipt"]:
        export, checkpoint = _clean_export()
        records = json.loads(export)
        records[0]["attrs"]["marker"] = 99
        tampered = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False)
        fixtures.append(("tampered", tampered, checkpoint))
    if spec["rehash_replacement"]:
        _, checkpoint = _clean_export()
        fixtures.append(("rehash", _replaced_export(), checkpoint))
    if spec["unanchored_rehash_limit"]:
        fixtures.append(("unanchored", _replaced_export(), None))
    if spec["truncated_prefix"]:
        export, checkpoint = _clean_export()
        records = json.loads(export)
        prefix = json.dumps(records[:2], sort_keys=True, separators=(",", ":"), allow_nan=False)
        fixtures.append(("truncated", prefix, checkpoint))
    if spec["empty_genesis"]:
        fixtures.append(("genesis", "[]", {"depth": 0, "head": KERNEL_GENESIS}))
    if spec["multi_run"]:
        export, checkpoint = _clean_export((7, 8, 9))
        fixtures.append(("clean-run2", export, checkpoint))
    if not fixtures:
        raise ChainError("SYNTH:NO_FIXTURES_SELECTED")
    return fixtures


def build_synth_rundir(root: str, spec: Dict[str, bool]):
    """Render fixture files under root/runs/<name>/ and return records.

    Returns (records, relpaths). The export is rendered as the exact
    canonical bytes the kernel's to_json produces (ts stripped); the
    checkpoint, when present, is rendered beside it. relpaths are
    run-relative POSIX paths and the records embed the same inputs they
    render, so replay never depends on the filesystem.
    """
    fixtures = synth_fixture_set(spec)
    if not isinstance(root, str) or not root:
        raise ChainError("SYNTH:ROOT_MALFORMED")
    records = []
    relpaths = []
    for name, export, checkpoint in fixtures:
        rel_chain = "runs/%s/chain.json" % name
        path_chain = os.path.join(root, rel_chain.replace("/", os.sep))
        os.makedirs(os.path.dirname(path_chain), exist_ok=True)
        with open(path_chain, "wb") as handle:
            handle.write(export.encode("utf-8"))
        relpaths.append(rel_chain)
        if checkpoint is not None:
            rel_ck = "runs/%s/checkpoint.json" % name
            path_ck = os.path.join(root, rel_ck.replace("/", os.sep))
            with open(path_ck, "wb") as handle:
                handle.write(_strict_canon(checkpoint))
            relpaths.append(rel_ck)
        records.append(
            make_record("runs/%s/receipt.json" % name, export, checkpoint)
        )
    return records, relpaths


def probe_engines() -> Dict[str, Any]:
    """MEASURE the kernel's own deterministic controls c1-c10.

    Probes are measurements, not assertions of quality: each control
    reports ok honestly. Every probe is offline and crypto-free (the chain
    module is stdlib + optional torch; SHA3-256 is hashlib), so the set
    replays identically in every environment.
    """
    probes: List[Dict[str, Any]] = []

    def measure(pid: str, fn) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001 - probe must never crash the bundle
            ok, detail = False, "EXC:" + type(exc).__name__
        probes.append({"probe": pid, "ok": bool(ok), "detail": str(detail)})

    def _c1():
        one = _demo_chain((0, 1, 2))
        two = _demo_chain((0, 1, 2))
        digests_one = [r["digest"] for r in one.tail(3)]
        digests_two = [r["digest"] for r in two.tail(3)]
        return digests_one == digests_two and all(
            _hex64(d) for d in digests_one
        ), "emit_digest_deterministic_across_chains"

    def _c2():
        one = UnifiedReceiptChain()
        two = UnifiedReceiptChain()
        one.emit("governed_norm", "rms_norm", {"a": 1, "b": 2})
        two.emit("governed_norm", "rms_norm", {"b": 2, "a": 1})
        return (
            one.tail(1)[0]["digest"] == two.tail(1)[0]["digest"],
            "canon_sorted_compact_key_order",
        )

    def _c3():
        chain = UnifiedReceiptChain()
        return (
            KERNEL_GENESIS == "0" * 64
            and chain.head() == KERNEL_GENESIS
            and chain.count() == 0
            and chain.verify() == (True, 0, -1),
            "genesis_contract_empty_chain",
        )

    def _c4():
        chain = _demo_chain((0, 1, 2))
        receipts = chain.tail(3)
        linked = (
            receipts[0]["prev"] == KERNEL_GENESIS
            and receipts[0]["seq"] == 0
            and receipts[1]["prev"] == receipts[0]["digest"]
            and receipts[2]["prev"] == receipts[1]["digest"]
            and [r["seq"] for r in receipts] == [0, 1, 2]
        )
        return linked, "linked_emit_idiom"

    def _c5():
        export, checkpoint = _clean_export()
        unanchored = UnifiedReceiptChain.verify_json(export)
        anchored = UnifiedReceiptChain.verify_json(
            export, expected_head=checkpoint["head"], expected_depth=checkpoint["depth"]
        )
        return (
            unanchored == (True, 3, -1) and anchored == (True, 3, -1),
            "clean_export_verifies_both_modes",
        )

    def _c6():
        export, _ = _clean_export()
        records = json.loads(export)
        records[0]["attrs"]["marker"] = 99
        tampered = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return UnifiedReceiptChain.verify_json(tampered) == (False, 3, 0), "tamper_fails_closed"

    def _c7():
        return (
            UnifiedReceiptChain.verify_json(_replaced_export()) == (True, 3, -1),
            "unanchored_limit_honest_never_upgraded",
        )

    def _c8():
        _, checkpoint = _clean_export()
        observed = UnifiedReceiptChain.verify_json(
            _replaced_export(),
            expected_head=checkpoint["head"],
            expected_depth=checkpoint["depth"],
        )
        return observed == (False, 3, 3), "checkpoint_binding_catches_replacement"

    def _c9():
        dup = '[{"seq":0,"seq":0}]'
        nonfinite = '[{"seq":0,"eps":NaN}]'
        return (
            UnifiedReceiptChain.verify_json(dup) == (False, 0, 0)
            and UnifiedReceiptChain.verify_json(nonfinite) == (False, 0, 0),
            "strict_load_dup_and_nonfinite_refused",
        )

    def _c10():
        refused = False
        try:
            UnifiedReceiptChain.verify_json(
                "[]", expected_head="f" * 64, expected_depth=0
            )
        except ValueError:
            refused = True
        genesis_ok = UnifiedReceiptChain.verify_json(
            "[]", expected_head=KERNEL_GENESIS, expected_depth=0
        )
        export, checkpoint = _clean_export()
        records = json.loads(export)
        prefix = json.dumps(records[:2], sort_keys=True, separators=(",", ":"), allow_nan=False)
        truncated = UnifiedReceiptChain.verify_json(
            prefix, expected_head=checkpoint["head"], expected_depth=checkpoint["depth"]
        )
        return (
            refused
            and genesis_ok == (True, 0, -1)
            and truncated == (False, 2, 2),
            "checkpoint_contract_genesis_pairing_and_extent",
        )

    measure("c1_emit_digest_determinism", _c1)
    measure("c2_canon_sorted_compact", _c2)
    measure("c3_genesis_contract", _c3)
    measure("c4_linked_emit_idiom", _c4)
    measure("c5_clean_export_verifies", _c5)
    measure("c6_tamper_fails_closed", _c6)
    measure("c7_unanchored_limit_honest", _c7)
    measure("c8_checkpoint_binding", _c8)
    measure("c9_strict_load_refusals", _c9)
    measure("c10_checkpoint_contract", _c10)

    return {
        "probes": probes,
        "n_total": len(probes),
        "n_ok": sum(1 for p in probes if p["ok"]),
        "all_ok": all(p["ok"] for p in probes),
    }


def probe_machine() -> Dict[str, Any]:
    """Machine facts, number-or-UNAVAILABLE. Reported, never gating."""
    cpu = os.cpu_count()
    if isinstance(cpu, int) and cpu > 0:
        cpu_report: Any = cpu
    else:
        cpu_report = "UNAVAILABLE"
    ram_report: Any = "UNAVAILABLE"  # no stdlib RAM probe; honest unavailable
    return {"cpu": cpu_report, "ram": ram_report}
