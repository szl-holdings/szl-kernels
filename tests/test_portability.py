# SPDX-License-Identifier: Apache-2.0
# © 2026 SZL Holdings · Stephen P. Lutar · ORCID 0009-0001-0110-4173
"""Adversarial test suite for the szl-kernels portability chain (FA4/TK lane).

Every vector is deterministic and offline. The suite asserts:
- records embed kernel-computed receipt-run reports (never a report parameter)
- parity is recomputed on every replay; honest EMIT_REFUSED refusals and the
  honest zero-depth empty run are valid evidence, never coerced
- the chain is fail-closed: tamper, forge, orphan, or go nonfinite and it
  rejects
- probes measure the kernel's own controls honestly
- no receipt authorizes trust: production_admission stays NOT_EVALUATED and
  Λ stays Conjecture 1 — untouched

The port never fingerprints tensors (JSON-able attrs only), so this suite
runs identically with or without torch; the kernel's optional-torch branch is
never reached by anything under test.
"""

import copy
import json
import os

import pytest

from szl_kernels import portability as sp
from szl_kernels._chain import GENESIS as KERNEL_GENESIS
from szl_kernels._chain import UnifiedReceiptChain

SPEC_ALL = {
    "clean_run": True,
    "emit_refused": True,
    "empty_run": True,
    "lambda_advisory": True,
    "multi_run": True,
}

SPEC_MIN = {
    "clean_run": True,
    "emit_refused": False,
    "empty_run": False,
    "lambda_advisory": False,
    "multi_run": False,
}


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


def _clean_record(relpath="runs/clean/receipt.json"):
    return sp.make_record(relpath, _demo_ops())


def _chain_with_clean_record():
    record = _clean_record()
    chain = sp.build_chain([record], SPEC_MIN)
    return chain, record


# --- strict_load -----------------------------------------------------------


def test_strict_load_accepts_plain_object():
    obj = sp.strict_load('{"a": 1, "b": [true, null, "x"]}')
    assert obj == {"a": 1, "b": [True, None, "x"]}


def test_strict_load_refuses_duplicate_keys():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load('{"a": 1, "a": 2}')
    assert "STRICT_LOAD_DUPLICATE_KEY" in str(caught.value)


def test_strict_load_refuses_nan():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load('{"a": NaN}')
    assert "STRICT_LOAD_NONFINITE" in str(caught.value)


def test_strict_load_refuses_infinity():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load('{"a": Infinity}')
    assert "STRICT_LOAD_NONFINITE" in str(caught.value)


def test_strict_load_refuses_neg_infinity():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load('{"a": -Infinity}')
    assert "STRICT_LOAD_NONFINITE" in str(caught.value)


def test_strict_load_refuses_malformed_text():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load('{"a": 1,,}')
    assert "STRICT_LOAD_MALFORMED" in str(caught.value)


def test_strict_load_refuses_non_string():
    with pytest.raises(sp.ChainError) as caught:
        sp.strict_load({"a": 1})
    assert "STRICT_LOAD_MALFORMED" in str(caught.value)


# --- normalize_relpath ------------------------------------------------------


def test_normalize_backslash_to_posix():
    assert sp.normalize_relpath("runs\\clean\\receipt.json") == "runs/clean/receipt.json"


def test_normalize_refuses_drive_prefix():
    with pytest.raises(sp.ChainError) as caught:
        sp.normalize_relpath("C:/runs/receipt.json")
    assert "RELPATH_DRIVE_PREFIX_REFUSED" in str(caught.value)


def test_normalize_refuses_absolute():
    with pytest.raises(sp.ChainError) as caught:
        sp.normalize_relpath("/runs/receipt.json")
    assert "RELPATH_ABSOLUTE_REFUSED" in str(caught.value)
    with pytest.raises(sp.ChainError):
        sp.normalize_relpath("\\runs\\receipt.json")


def test_normalize_refuses_traversal():
    with pytest.raises(sp.ChainError) as caught:
        sp.normalize_relpath("runs/../receipt.json")
    assert "RELPATH_TRAVERSAL_REFUSED" in str(caught.value)


def test_normalize_refuses_empty_and_non_string():
    with pytest.raises(sp.ChainError):
        sp.normalize_relpath("")
    with pytest.raises(sp.ChainError):
        sp.normalize_relpath(None)


def test_normalize_refuses_empty_component():
    with pytest.raises(sp.ChainError) as caught:
        sp.normalize_relpath("runs//receipt.json")
    assert "RELPATH_MALFORMED" in str(caught.value)


# --- make_record -----------------------------------------------------------


def test_make_record_runs_kernel_and_embeds_report():
    record = _clean_record()
    report = record["recorded_report"]
    assert record["relpath"] == "runs/clean/receipt.json"
    assert report["schema"] == sp.RUN_SCHEMA
    assert report["state"] == "MEASURED"
    assert len(report["receipts"]) == 3
    assert report["checkpoint"]["schema"] == "szl.receipt-checkpoint/v1"
    assert report["checkpoint"]["depth"] == 3
    assert report["verify"]["ok"] is True
    assert report["verify"]["depth"] == 3
    assert report["verify"]["first_break"] == -1
    assert all(sp._hash_is_hex64(r["digest"]) for r in report["receipts"])


def test_make_record_report_matches_direct_kernel_call():
    record = _clean_record()
    chain = UnifiedReceiptChain()
    for kernel, op, attrs in _demo_ops():
        chain.emit(kernel, op, attrs)
    projected = [
        {key: rec[key] for key in ("seq", "kernel", "op", "attrs", "prev", "digest")}
        for rec in chain.tail(chain.count())
    ]
    report = record["recorded_report"]
    assert report["receipts"] == projected
    assert report["checkpoint"] == chain.checkpoint()
    ok, depth, first_break = chain.verify()
    assert report["verify"] == {"ok": ok, "depth": depth, "first_break": first_break}


def test_make_record_report_omits_unhashed_ts():
    record = _clean_record()
    for receipt in record["recorded_report"]["receipts"]:
        assert "ts" not in receipt  # deterministic projection, offline replay


def test_make_record_refused_attrs_is_valid_evidence():
    record = sp.make_record(
        "runs/refused/receipt.json",
        [["energy_core", "measure_energy", "attrs-not-an-object"]],
    )
    report = record["recorded_report"]
    assert report["state"] == "EMIT_REFUSED"
    assert report["error"] == "TypeError"
    assert report["detail"] == "receipt attrs must be a JSON object"
    assert sp.replay_record(record)["parity"] is True  # reproducing the refusal passes


def test_make_record_empty_ops_is_measured_zero():
    record = sp.make_record("runs/empty/receipt.json", [])
    report = record["recorded_report"]
    assert report["state"] == "MEASURED"
    assert report["receipts"] == []
    assert report["checkpoint"]["depth"] == 0
    assert report["checkpoint"]["head"] == KERNEL_GENESIS
    assert report["verify"] == {"ok": True, "depth": 0, "first_break": -1}
    assert sp.replay_record(record)["parity"] is True  # honest zero, parity PASS


def test_make_record_refuses_non_list_ops():
    with pytest.raises(sp.ChainError) as caught:
        sp.make_record("runs/x/receipt.json", "not-a-list")
    assert "OPS_MALFORMED" in str(caught.value)


def test_make_record_refuses_non_sequence_entry():
    with pytest.raises(sp.ChainError) as caught:
        sp.make_record("runs/x/receipt.json", [["ok", "op", {}], 42])
    assert "OPS_ENTRY_MALFORMED" in str(caught.value)


def test_make_record_refuses_wrong_arity_entry():
    with pytest.raises(sp.ChainError) as caught:
        sp.make_record("runs/x/receipt.json", [["governed_norm", "rms_norm", {}, "extra"]])
    assert "OPS_ENTRY_MALFORMED" in str(caught.value)


def test_make_record_refuses_non_string_kernel():
    with pytest.raises(sp.ChainError) as caught:
        sp.make_record("runs/x/receipt.json", [[7, "rms_norm", {}]])
    assert "OPS_ENTRY_MALFORMED" in str(caught.value)


def test_make_record_refuses_non_string_op():
    with pytest.raises(sp.ChainError) as caught:
        sp.make_record("runs/x/receipt.json", [["governed_norm", 7, {}]])
    assert "OPS_ENTRY_MALFORMED" in str(caught.value)


def test_make_record_normalizes_relpath():
    record = sp.make_record("runs\\clean\\receipt.json", _demo_ops())
    assert record["relpath"] == "runs/clean/receipt.json"


def test_make_record_deterministic():
    one = _clean_record()
    two = _clean_record()
    assert sp.canonical(one) == sp.canonical(two)


# --- replay / record_id ----------------------------------------------------


def test_replay_parity_pass_on_honest_record():
    assert sp.replay_record(_clean_record())["parity"] is True


def test_replay_parity_fail_on_tampered_report():
    record = _clean_record()
    record["recorded_report"]["receipts"][0]["attrs"]["eps"] = 9e-06
    assert sp.replay_record(record)["parity"] is False


def test_replay_parity_fail_on_tampered_ops():
    record = _clean_record()
    record["ops"][0][2]["out_digest"] = "f" * 64
    assert sp.replay_record(record)["parity"] is False


def test_replay_parity_fail_on_tampered_state():
    record = sp.make_record("runs/refused/receipt.json", [["energy_core", "measure_energy", "not-an-object"]])
    record["recorded_report"]["state"] = "MEASURED"  # refusal upgraded = forgery
    assert sp.replay_record(record)["parity"] is False


def test_replay_rejects_missing_fields():
    record = _clean_record()
    del record["recorded_report"]
    with pytest.raises(sp.ChainError) as caught:
        sp.replay_record(record)
    assert "RECORD_MISSING_FIELD" in str(caught.value)


def test_record_id_changes_on_tamper():
    record = _clean_record()
    before = sp.record_id(record)
    record["ops"][2][2]["source"] = "forged"
    assert sp.record_id(record) != before


# --- build_chain -----------------------------------------------------------


def test_build_chain_basic_fields():
    chain, _ = _chain_with_clean_record()
    assert chain["kind"] == sp.CHAIN_KIND
    assert chain["spec"] == SPEC_MIN
    assert chain["prev"] == sp.GENESIS == KERNEL_GENESIS
    assert chain["signature"] == sp.UNSIGNED_HONEST
    assert chain["production_admission"] == "NOT_EVALUATED"
    assert chain["lambda_status"] == sp.LAMBDA_STATUS
    assert chain["labels"] == sp.LABELS_HONESTY["labels"]
    assert len(chain["records"]) == 1


def test_build_chain_inputs_are_record_hashes():
    chain, record = _chain_with_clean_record()
    assert chain["inputs"]["runs/clean/receipt.json"] == sp.record_id(record)


def test_build_chain_refuses_empty_records():
    with pytest.raises(sp.ChainError) as caught:
        sp.build_chain([], SPEC_MIN)
    assert "BUILD:NO_RECORDS" in str(caught.value)


def test_build_chain_refuses_non_bool_spec():
    spec = dict(SPEC_MIN)
    spec["clean_run"] = 1
    with pytest.raises(sp.ChainError) as caught:
        sp.build_chain([_clean_record()], spec)
    assert "SPEC_FLAG_NOT_BOOL" in str(caught.value)


def test_build_chain_refuses_unknown_spec_flag():
    spec = dict(SPEC_MIN)
    spec["extra_flag"] = True
    with pytest.raises(sp.ChainError) as caught:
        sp.build_chain([_clean_record()], spec)
    assert "SPEC_UNKNOWN_FLAG" in str(caught.value)


def test_build_chain_refuses_missing_spec_flag():
    spec = dict(SPEC_MIN)
    del spec["clean_run"]
    with pytest.raises(sp.ChainError) as caught:
        sp.build_chain([_clean_record()], spec)
    assert "SPEC_MISSING_FLAG" in str(caught.value)


def test_build_chain_refuses_duplicate_relpath():
    with pytest.raises(sp.ChainError) as caught:
        sp.build_chain([_clean_record(), _clean_record()], SPEC_MIN)
    assert "BUILD:DUPLICATE_RELPATH" in str(caught.value)


def test_build_chain_prev_linking():
    chain1, _ = _chain_with_clean_record()
    record2 = sp.make_record("runs/second/receipt.json", _demo_ops())
    chain2 = sp.build_chain([record2], SPEC_MIN, prev=chain1["self_hash"])
    assert chain2["prev"] == chain1["self_hash"]


def test_build_chain_self_hash_blank_idiom():
    chain, _ = _chain_with_clean_record()
    recomputed = copy.deepcopy(chain)
    recomputed["self_hash"] = ""
    expected = sp._sha256_hex(sp._strict_canon(recomputed))
    assert chain["self_hash"] == expected


def test_build_chain_refuses_nonfinite_record():
    record = _clean_record()
    record["recorded_report"]["smuggled"] = float("nan")
    with pytest.raises(sp.ChainError) as caught:
        sp.build_chain([record], SPEC_MIN)
    assert "NONFINITE_REFUSED" in str(caught.value)


def test_build_chain_seals_refused_run_as_honest_evidence():
    record = sp.make_record(
        "runs/refused/receipt.json", [["energy_core", "measure_energy", "attrs-not-an-object"]]
    )
    chain = sp.build_chain([record], SPEC_MIN)
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "VERIFIED"
    assert verdict["parity_pass"] == 1  # honest refusals verify by parity


# --- verify_receipts -------------------------------------------------------


def test_verify_honest_chain_verified():
    chain, _ = _chain_with_clean_record()
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "VERIFIED"
    assert verdict["fail_reasons"] == []
    assert verdict["n_audited"] == 1
    assert verdict["parity_pass"] == 1
    assert verdict["production_admission"] == "NOT_EVALUATED"
    assert verdict["lambda_status"] == sp.LAMBDA_STATUS


def test_verify_tampered_record_rejects():
    chain, _ = _chain_with_clean_record()
    chain["records"][0]["recorded_report"]["receipts"][0]["attrs"]["eps"] = 9e-06
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    # tampering a sealed record breaks the input hash before parity is reached
    assert any("INPUT_HASH_MISMATCH" in r for r in verdict["fail_reasons"])
    assert any("SELF_HASH_MISMATCH" in r for r in verdict["fail_reasons"])


def test_verify_parity_fail_with_consistent_hash():
    # parity-fail path: report tampered but the input hash re-rendered to
    # match, so verification reaches the replay and computes parity False
    chain, _ = _chain_with_clean_record()
    record = chain["records"][0]
    record["recorded_report"]["receipts"][0]["attrs"]["eps"] = 9e-06
    chain["inputs"][record["relpath"]] = sp._sha256_hex(sp._strict_canon(record))
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("PARITY_FAIL" in r for r in verdict["fail_reasons"])
    assert verdict["parity_pass"] == 0


def test_verify_tampered_inputs_rejects():
    chain, _ = _chain_with_clean_record()
    chain["records"][0]["ops"][0][2]["out_digest"] = "9" * 64
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("INPUT_HASH_MISMATCH" in r for r in verdict["fail_reasons"])


def test_verify_orphan_input_rejects():
    chain, _ = _chain_with_clean_record()
    chain["inputs"]["runs/ghost/receipt.json"] = "0" * 64
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("INPUT_ORPHAN" in r for r in verdict["fail_reasons"])


def test_verify_missing_record_input_rejects():
    chain, _ = _chain_with_clean_record()
    del chain["inputs"]["runs/clean/receipt.json"]
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("INPUT_HASH_MISMATCH" in r for r in verdict["fail_reasons"])


def test_verify_wrong_kind_raises():
    chain, _ = _chain_with_clean_record()
    chain["kind"] = "other/v9"
    with pytest.raises(sp.ChainError) as caught:
        sp.verify_receipts(chain)
    assert "KIND_MISMATCH" in str(caught.value)


def test_verify_forged_signature_rejects():
    chain, _ = _chain_with_clean_record()
    chain["signature"] = "MERKLE_SIGNED_BY_SOMEONE"
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("SIGNATURE_NOT_UNSIGNED_HONEST" in r for r in verdict["fail_reasons"])


def test_verify_self_hash_mismatch_rejects():
    chain, _ = _chain_with_clean_record()
    chain["self_hash"] = "f" * 64
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("SELF_HASH_MISMATCH" in r for r in verdict["fail_reasons"])


def test_verify_lambda_status_tamper_rejects():
    chain, _ = _chain_with_clean_record()
    chain["lambda_status"] = "Conjecture 2 (upgraded by this chain)"
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("SELF_HASH_MISMATCH" in r for r in verdict["fail_reasons"])


def test_verify_bad_prev_rejects():
    chain, _ = _chain_with_clean_record()
    chain["prev"] = "xyz"
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("PREV_MALFORMED" in r for r in verdict["fail_reasons"])


def test_verify_non_dict_raises():
    with pytest.raises(sp.ChainError) as caught:
        sp.verify_receipts(["not", "a", "chain"])
    assert "VERIFY:CHAIN_MALFORMED" in str(caught.value)


def test_verify_production_admission_stays_not_evaluated():
    chain, _ = _chain_with_clean_record()
    chain["production_admission"] = "ADMIT"
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    # the honest verdict itself never carries admission
    assert verdict["production_admission"] == "NOT_EVALUATED"


def test_verify_wall_ms_reported_never_gates():
    chain, _ = _chain_with_clean_record()
    verdict = sp.verify_receipts(chain)
    assert verdict["wall_ms"] is None or isinstance(verdict["wall_ms"], (int, float))
    assert verdict["decision"] == "VERIFIED"  # timing never influenced it


def test_verify_rejects_records_without_list():
    chain, _ = _chain_with_clean_record()
    chain["records"] = {"relpath": "runs/clean/receipt.json"}
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("RECORDS_MALFORMED" in r for r in verdict["fail_reasons"])


def test_verify_shape_error_recorded_and_not_audited():
    # a structurally broken record is recorded as a fail reason and never
    # counted as audited; the input hash is re-rendered to match so the
    # verdict comes from the record-shape refusal itself
    chain, _ = _chain_with_clean_record()
    record = chain["records"][0]
    record["ops"] = "not-a-list"
    record["recorded_report"] = {"state": "FAKE"}
    chain["inputs"][record["relpath"]] = sp._sha256_hex(sp._strict_canon(record))
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("OPS_MALFORMED" in r for r in verdict["fail_reasons"])
    assert verdict["n_audited"] == 0


def test_verify_nonfinite_chain_recorded_not_crashed():
    chain, _ = _chain_with_clean_record()
    chain["records"][0]["recorded_report"]["smuggled"] = float("nan")
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("NONFINITE" in r or "CHAIN_NONFINITE" in r for r in verdict["fail_reasons"])


# --- synth fixtures --------------------------------------------------------


def test_synth_fixture_set_deterministic():
    one = sp.synth_fixture_set(SPEC_ALL)
    two = sp.synth_fixture_set(SPEC_ALL)
    assert sp.canonical(one) == sp.canonical(two)


def test_synth_all_flags_fixture_names():
    names = [name for name, _ in sp.synth_fixture_set(SPEC_ALL)]
    assert names == ["clean", "refused", "empty", "lambda", "clean-run2"]


def test_synth_no_fixtures_selected_raises():
    spec = {flag: False for flag in sp.SYNTH_SPEC_FLAGS}
    with pytest.raises(sp.ChainError) as caught:
        sp.synth_fixture_set(spec)
    assert "SYNTH:NO_FIXTURES_SELECTED" in str(caught.value)


def test_synth_fixture_statuses_honest():
    for name, ops in sp.synth_fixture_set(SPEC_ALL):
        record = sp.make_record("runs/%s/receipt.json" % name, ops)
        report = record["recorded_report"]
        if name == "clean":
            assert report["state"] == "MEASURED"
            assert report["checkpoint"]["depth"] == 3
        elif name == "refused":
            assert report["state"] == "EMIT_REFUSED"
            assert report["error"] == "TypeError"
        elif name == "empty":
            assert report["state"] == "MEASURED"
            assert report["checkpoint"]["depth"] == 0
        elif name == "lambda":
            assert report["state"] == "MEASURED"
            attrs = report["receipts"][0]["attrs"]
            assert attrs["advisory"] is True
            assert "Conjecture 1" in attrs["lambda_status"]
        # every fixture replays to the same honest report
        assert sp.replay_record(record)["parity"] is True


def test_build_synth_rundir_writes_canonical_files(tmp_path):
    records, relpaths = sp.build_synth_rundir(str(tmp_path), SPEC_ALL)
    assert len(records) == 5
    assert "runs/clean/ops.json" in relpaths
    assert "runs/empty/ops.json" in relpaths
    ops_path = os.path.join(str(tmp_path), "runs", "clean", "ops.json")
    with open(ops_path, "r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    assert loaded == _demo_ops()


def test_synth_rundir_records_replay_parity(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), SPEC_ALL)
    for record in records:
        assert sp.replay_record(record)["parity"] is True


def test_synth_chain_round_trip_verified(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), SPEC_ALL)
    chain = sp.build_chain(records, SPEC_ALL)
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "VERIFIED"
    assert verdict["n_audited"] == 5
    assert verdict["parity_pass"] == 5


def test_synth_rundir_refuses_bad_root():
    with pytest.raises(sp.ChainError) as caught:
        sp.build_synth_rundir("", SPEC_ALL)
    assert "SYNTH:ROOT_MALFORMED" in str(caught.value)


# --- probes ----------------------------------------------------------------


def test_probe_engines_measures_ten_controls():
    result = sp.probe_engines()
    assert result["n_total"] == 10
    assert [p["probe"] for p in result["probes"]][0] == "c1_emit_determinism"
    assert [p["probe"] for p in result["probes"]][-1] == "c10_kernel_surface_complete"


def test_probe_engines_all_ok():
    result = sp.probe_engines()
    assert result["all_ok"] is True
    assert result["n_ok"] == 10


def test_probe_engines_deterministic():
    one = sp.probe_engines()
    two = sp.probe_engines()
    assert sp.canonical(one) == sp.canonical(two)


def test_probe_machine_cpu_number_or_unavailable():
    machine = sp.probe_machine()
    assert isinstance(machine["cpu"], int) or machine["cpu"] == "UNAVAILABLE"


def test_probe_machine_ram_number_or_unavailable():
    machine = sp.probe_machine()
    assert isinstance(machine["ram"], int) or machine["ram"] == "UNAVAILABLE"


def test_labels_honesty_map():
    labels = sp.LABELS_HONESTY["labels"]
    for key in (
        "recorded_report",
        "parity",
        "inputs",
        "self_hash",
        "signature",
        "wall_ms",
        "production_admission",
        "lambda_status",
    ):
        assert key in labels
    assert "NOT_EVALUATED" in labels["production_admission"]
    assert "Conjecture 1" in labels["lambda_status"]


def test_kernel_doctrine_untouched_by_port():
    # the port must not have changed the kernel it replays
    chain = UnifiedReceiptChain()
    for kernel, op, attrs in _demo_ops():
        chain.emit(kernel, op, attrs)
    ok, depth, first_break = chain.verify()
    assert ok is True and depth == 3 and first_break == -1
    tampered = json.loads(chain.to_json())
    tampered[0]["attrs"]["eps"] = 9e-06
    ok2, _, _ = UnifiedReceiptChain.verify_json(
        json.dumps(tampered, sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
    assert ok2 is False  # kernel still fails closed on tamper
    advisory = UnifiedReceiptChain().emit_lambda(0.9, 0.5, True, 3)["attrs"]
    assert advisory["advisory"] is True  # kernel still stamps advisory honestly
