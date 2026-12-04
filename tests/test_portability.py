# SPDX-License-Identifier: Apache-2.0
# © 2026 SZL Holdings · Stephen P. Lutar · ORCID 0009-0001-0110-4173
"""Adversarial test suite for the szl-kernels portability chain (FA4/TK lane).

Every vector is deterministic and offline. The suite asserts:
- records embed kernel-computed verify_json verdicts (never a verdict
  parameter); parity is recomputed on every replay
- honest False verdicts (tamper, rehash replacement caught by checkpoint
  binding, truncated-prefix extent boundary) are valid evidence, recorded
  verbatim, never coerced; the kernel's unanchored-consistency limit is
  recorded verbatim, never upgraded to a replacement-detection claim
- the chain is fail-closed: tamper, forge, orphan, or go nonfinite and it
  rejects
- probes measure the kernel's own controls honestly
- no receipt authorizes trust: production_admission stays NOT_EVALUATED and
  Λ stays Conjecture 1 (open) — untouched
"""

import copy
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SRC = ROOT / "torch-ext" / "szl_kernels"

# This lane exercises the SOURCE package files (torch-ext/szl_kernels — the
# canonical implementation per the chain-drift-guard contract). Earlier-
# collected sibling tests (test_estate, test_miniembed) pin
# sys.modules["szl_kernels"] to the staged build variant
# (build/torch-universal), which has no portability submodule; replacing
# that cache entry measurably breaks sibling runs. So this suite loads the
# exact source files under a synthetic package alias: same bytes on disk,
# zero shared-state impact. The package-context import
# (from szl_kernels import portability) is additionally validated by the
# sandbox pre-gate, which imports the real package.
_ALIAS = "szl_kernels_fa4tk_src"
_pkg = types.ModuleType(_ALIAS)
_pkg.__path__ = [str(_SRC)]
sys.modules[_ALIAS] = _pkg


def _load(name):
    spec = importlib.util.spec_from_file_location(
        _ALIAS + "." + name, str(_SRC / (name + ".py"))
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_ALIAS + "." + name] = mod
    spec.loader.exec_module(mod)
    return mod


_chain_mod = _load("_chain")
sp = _load("portability")
KERNEL_GENESIS = _chain_mod.GENESIS
UnifiedReceiptChain = _chain_mod.UnifiedReceiptChain

import pytest  # noqa: E402

SPEC_ALL = {
    "clean_chain": True,
    "tamper_receipt": True,
    "rehash_replacement": True,
    "unanchored_rehash_limit": True,
    "truncated_prefix": True,
    "empty_genesis": True,
    "multi_run": True,
}

SPEC_MIN = {
    "clean_chain": True,
    "tamper_receipt": False,
    "rehash_replacement": False,
    "unanchored_rehash_limit": False,
    "truncated_prefix": False,
    "empty_genesis": False,
    "multi_run": False,
}


def _clean_fixture():
    return sp._clean_export()


def _clean_record(relpath="runs/clean/receipt.json"):
    export, checkpoint = _clean_fixture()
    return sp.make_record(relpath, export, checkpoint)


def _chain_with_clean_record():
    record = _clean_record()
    chain = sp.build_chain([record], SPEC_MIN)
    return chain, record


# --- strict_load -----------------------------------------------------------


def test_strict_load_accepts_plain_object():
    obj = sp.strict_load('{"a": 1, "b": [true, null, "x"]}')
    assert obj == {"a": 1, "b": [True, None, "x"]}


def test_strict_load_refuses_duplicate_keys():
    with pytest.raises(sp.ChainError, match="STRICT_LOAD_DUPLICATE_KEY"):
        sp.strict_load('{"a": 1, "a": 2}')


def test_strict_load_refuses_nan():
    with pytest.raises(sp.ChainError, match="STRICT_LOAD_NONFINITE"):
        sp.strict_load('{"a": NaN}')


def test_strict_load_refuses_infinity():
    with pytest.raises(sp.ChainError, match="STRICT_LOAD_NONFINITE"):
        sp.strict_load('{"a": Infinity}')


def test_strict_load_refuses_neg_infinity():
    with pytest.raises(sp.ChainError, match="STRICT_LOAD_NONFINITE"):
        sp.strict_load('{"a": -Infinity}')


def test_strict_load_refuses_malformed_text():
    with pytest.raises(sp.ChainError, match="STRICT_LOAD_MALFORMED"):
        sp.strict_load("{not json")


def test_strict_load_refuses_non_string():
    with pytest.raises(sp.ChainError, match="STRICT_LOAD_MALFORMED"):
        sp.strict_load({"already": "decoded"})


# --- normalize_relpath -----------------------------------------------------


def test_normalize_backslash_to_posix():
    assert sp.normalize_relpath("runs\\clean\\receipt.json") == "runs/clean/receipt.json"


def test_normalize_refuses_drive_prefix():
    with pytest.raises(sp.ChainError, match="RELPATH_DRIVE_PREFIX_REFUSED"):
        sp.normalize_relpath("C:/runs/clean/receipt.json")


def test_normalize_refuses_absolute():
    with pytest.raises(sp.ChainError, match="RELPATH_ABSOLUTE_REFUSED"):
        sp.normalize_relpath("/runs/clean/receipt.json")


def test_normalize_refuses_backslash_absolute():
    with pytest.raises(sp.ChainError, match="RELPATH_ABSOLUTE_REFUSED"):
        sp.normalize_relpath("\\runs\\clean\\receipt.json")


def test_normalize_refuses_traversal():
    with pytest.raises(sp.ChainError, match="RELPATH_TRAVERSAL_REFUSED"):
        sp.normalize_relpath("runs/../receipt.json")


def test_normalize_refuses_empty_and_non_string():
    with pytest.raises(sp.ChainError, match="RELPATH_MALFORMED"):
        sp.normalize_relpath("")
    with pytest.raises(sp.ChainError, match="RELPATH_MALFORMED"):
        sp.normalize_relpath(None)


def test_normalize_refuses_empty_component():
    with pytest.raises(sp.ChainError, match="RELPATH_MALFORMED"):
        sp.normalize_relpath("runs//receipt.json")


# --- make_record -----------------------------------------------------------


def test_make_record_runs_kernel_and_embeds_verdict():
    record = _clean_record()
    assert record["recorded_verdict"] == {"ok": True, "depth": 3, "first_break": -1}
    assert record["anchored"] is True
    assert record["checkpoint"]["depth"] == 3
    assert len(record["checkpoint"]["head"]) == 64


def test_make_record_unanchored_records_internal_consistency_only():
    export, _ = _clean_fixture()
    record = sp.make_record("runs/un/receipt.json", export, None)
    assert record["anchored"] is False
    assert record["checkpoint"] is None
    assert record["recorded_verdict"] == {"ok": True, "depth": 3, "first_break": -1}


def test_make_record_tamper_path_is_valid_evidence():
    export, checkpoint = _clean_fixture()
    records = json.loads(export)
    records[0]["attrs"]["marker"] = 99
    tampered = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False)
    record = sp.make_record("runs/tampered/receipt.json", tampered, checkpoint)
    assert record["recorded_verdict"] == {"ok": False, "depth": 3, "first_break": 0}
    assert sp.replay_record(record)["parity"] is True


def test_make_record_unanchored_rehash_limit_recorded_verbatim():
    """The kernel's own limit: a fully rehashed replacement still verifies
    True unanchored. Recorded verbatim, never upgraded to a claim that
    unanchored verification detects replacement."""
    record = sp.make_record("runs/rehash/receipt.json", sp._replaced_export(), None)
    assert record["recorded_verdict"] == {"ok": True, "depth": 3, "first_break": -1}
    assert sp.replay_record(record)["parity"] is True
    labels = sp.LABELS_HONESTY["labels"]
    assert "internal consistency only" in labels["unanchored_limit"]


def test_make_record_anchored_rehash_is_honest_failure():
    _, checkpoint = _clean_fixture()
    record = sp.make_record("runs/rehash/receipt.json", sp._replaced_export(), checkpoint)
    assert record["recorded_verdict"] == {"ok": False, "depth": 3, "first_break": 3}
    assert sp.replay_record(record)["parity"] is True


def test_make_record_refuses_non_str_chain_json():
    with pytest.raises(sp.ChainError, match="VERDICT:CHAIN_JSON_MALFORMED"):
        sp.make_record("runs/x/receipt.json", ["not", "a", "string"], None)


def test_make_record_normalizes_relpath():
    record = _clean_record(relpath="runs\\clean\\receipt.json")
    assert record["relpath"] == "runs/clean/receipt.json"


def test_make_record_deterministic():
    one = _clean_record()
    two = _clean_record()
    assert one == two
    assert sp.record_id(one) == sp.record_id(two)


def test_make_record_refuses_bad_checkpoint_shapes():
    export, checkpoint = _clean_fixture()
    bad_shapes = [
        {"depth": -1, "head": checkpoint["head"]},
        {"depth": 3, "head": "nothex" * 8},
        {"depth": 3, "head": 12345},
        {"depth": "3", "head": checkpoint["head"]},
        {"depth": 0, "head": checkpoint["head"]},
        {"depth": 3, "head": KERNEL_GENESIS},
        {"depth": 3},
        {"depth": 3, "head": checkpoint["head"], "extra": 1},
        ["depth", "head"],
    ]
    for bad in bad_shapes:
        with pytest.raises(sp.ChainError):
            sp.make_record("runs/x/receipt.json", export, bad)


def test_run_verdict_genesis_pairing_is_typed():
    export, checkpoint = _clean_fixture()
    with pytest.raises(sp.ChainError, match="CHECKPOINT_GENESIS_PAIRING"):
        sp.run_verdict(export, {"depth": 0, "head": "f" * 64})


def test_run_verdict_empty_export_genesis_checkpoint():
    verdict = sp.run_verdict("[]", {"depth": 0, "head": KERNEL_GENESIS})
    assert verdict == {"ok": True, "depth": 0, "first_break": -1}


# --- replay ----------------------------------------------------------------


def test_replay_parity_pass_on_honest_record():
    outcome = sp.replay_record(_clean_record())
    assert outcome["parity"] is True
    assert outcome["relpath"] == "runs/clean/receipt.json"


def test_replay_parity_fail_on_tampered_verdict():
    record = _clean_record()
    record["recorded_verdict"]["ok"] = False
    assert sp.replay_record(record)["parity"] is False


def test_replay_parity_fail_on_tampered_export():
    record = _clean_record()
    records = json.loads(record["chain_json"])
    records[1]["attrs"]["marker"] = 42
    record["chain_json"] = json.dumps(
        records, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    assert sp.replay_record(record)["parity"] is False


def test_replay_parity_fail_on_swapped_checkpoint():
    export_one, _ = sp._clean_export((0, 1, 2))
    _, checkpoint_two = sp._clean_export((7, 8, 9))
    record = sp.make_record("runs/swap/receipt.json", export_one, checkpoint_two)
    assert record["recorded_verdict"]["ok"] is False
    assert sp.replay_record(record)["parity"] is True
    record2 = dict(record, checkpoint=checkpoint_two, recorded_verdict=dict(record["recorded_verdict"], ok=True))
    assert sp.replay_record(record2)["parity"] is False


def test_replay_rejects_missing_fields():
    record = _clean_record()
    broken = {k: v for k, v in record.items() if k != "anchored"}
    with pytest.raises(sp.ChainError, match="REPLAY:RECORD_MISSING_FIELD:anchored"):
        sp.replay_record(broken)


def test_replay_rejects_anchor_mismatch():
    record = _clean_record()
    bad = dict(record, anchored=False)
    with pytest.raises(sp.ChainError, match="REPLAY:RECORD_ANCHOR_MISMATCH"):
        sp.replay_record(bad)


def test_record_id_changes_on_tamper():
    record = _clean_record()
    rid = sp.record_id(record)
    tampered = copy.deepcopy(record)
    tampered["checkpoint"]["depth"] = 2
    assert sp.record_id(tampered) != rid


# --- build_chain -----------------------------------------------------------


def test_build_chain_basic_fields():
    chain, record = _chain_with_clean_record()
    assert chain["kind"] == sp.CHAIN_KIND
    assert chain["prev"] == sp.GENESIS
    assert chain["signature"] == sp.UNSIGNED_HONEST
    assert chain["production_admission"] == "NOT_EVALUATED"
    assert "Conjecture 1" in chain["lambda_status"]
    assert chain["records"] == [record]
    assert chain["spec"] == SPEC_MIN


def test_build_chain_inputs_are_record_hashes():
    chain, record = _chain_with_clean_record()
    assert chain["inputs"]["runs/clean/receipt.json"] == sp.record_id(record)


def test_build_chain_refuses_empty_records():
    with pytest.raises(sp.ChainError, match="BUILD:NO_RECORDS"):
        sp.build_chain([], SPEC_MIN)


def test_build_chain_refuses_non_bool_spec():
    spec = dict(SPEC_MIN, clean_chain=1)
    with pytest.raises(sp.ChainError, match="BUILD:SPEC_FLAG_NOT_BOOL:clean_chain"):
        sp.build_chain([_clean_record()], spec)


def test_build_chain_refuses_unknown_spec_flag():
    spec = dict(SPEC_MIN, surprise=True)
    with pytest.raises(sp.ChainError, match="BUILD:SPEC_UNKNOWN_FLAG:surprise"):
        sp.build_chain([_clean_record()], spec)


def test_build_chain_refuses_missing_spec_flag():
    spec = {k: v for k, v in SPEC_MIN.items() if k != "multi_run"}
    with pytest.raises(sp.ChainError, match="BUILD:SPEC_MISSING_FLAG:multi_run"):
        sp.build_chain([_clean_record()], spec)


def test_build_chain_refuses_duplicate_relpath():
    records = [_clean_record(), _clean_record()]
    with pytest.raises(sp.ChainError, match="BUILD:DUPLICATE_RELPATH"):
        sp.build_chain(records, SPEC_MIN)


def test_build_chain_prev_linking():
    chain, record = _chain_with_clean_record()
    child = sp.build_chain([record], SPEC_MIN, prev=chain["self_hash"])
    assert child["prev"] == chain["self_hash"]


def test_build_chain_self_hash_blank_idiom():
    chain, _ = _chain_with_clean_record()
    blanked = dict(chain, self_hash="")
    expect = sp._sha256_hex(sp._strict_canon(blanked))
    assert chain["self_hash"] == expect


def test_build_chain_refuses_nan_verdict_depth():
    export, checkpoint = _clean_fixture()
    record = sp.make_record("runs/nan/receipt.json", export, checkpoint)
    record["recorded_verdict"]["depth"] = float("nan")
    with pytest.raises(sp.ChainError, match="RECORD_VERDICT_DEPTH_MALFORMED"):
        sp.build_chain([record], SPEC_MIN)


def test_build_chain_prev_must_be_hex64():
    with pytest.raises(sp.ChainError, match="BUILD:PREV_MALFORMED"):
        sp.build_chain([_clean_record()], SPEC_MIN, prev="short")


# --- verify_receipts ------------------------------------------------------


def test_verify_honest_chain_verified():
    chain, _ = _chain_with_clean_record()
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "VERIFIED"
    assert verdict["fail_reasons"] == []
    assert verdict["n_audited"] == 1
    assert verdict["parity_pass"] == 1
    assert isinstance(verdict["wall_ms"], (int, float))


def test_verify_tampered_record_rejects():
    chain, _ = _chain_with_clean_record()
    chain["records"][0]["chain_json"] = "[]"
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("INPUT_HASH_MISMATCH" in r for r in verdict["fail_reasons"])


def test_verify_parity_fail_with_consistent_hash_rejects():
    chain, record = _chain_with_clean_record()
    record["recorded_verdict"]["first_break"] = 0
    chain["records"] = [record]
    chain["inputs"][record["relpath"]] = sp.record_id(record)
    chain["self_hash"] = sp._sha256_hex(sp._strict_canon(dict(chain, self_hash="")))
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("PARITY_FAIL" in r for r in verdict["fail_reasons"])


def test_verify_tampered_inputs_rejects():
    chain, _ = _chain_with_clean_record()
    chain["inputs"]["runs/clean/receipt.json"] = "0" * 64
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
    chain["inputs"] = {}
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("INPUT_HASH_MISMATCH" in r for r in verdict["fail_reasons"])


def test_verify_wrong_kind_raises():
    chain, _ = _chain_with_clean_record()
    chain["kind"] = "someone/elses-chain/v1"
    with pytest.raises(sp.ChainError, match="VERIFY:KIND_MISMATCH"):
        sp.verify_receipts(chain)


def test_verify_forged_signature_rejects():
    chain, _ = _chain_with_clean_record()
    chain["signature"] = "SIGNED_BY_SOMEONE"
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert "SIGNATURE_NOT_UNSIGNED_HONEST" in verdict["fail_reasons"]


def test_verify_self_hash_mismatch_rejects():
    chain, _ = _chain_with_clean_record()
    chain["self_hash"] = "1" * 64
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert "SELF_HASH_MISMATCH" in verdict["fail_reasons"]


def test_verify_lambda_status_tamper_rejects():
    chain, _ = _chain_with_clean_record()
    chain["lambda_status"] = "PROVEN_TRUST"
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert "SELF_HASH_MISMATCH" in verdict["fail_reasons"]


def test_verify_bad_prev_rejects():
    chain, _ = _chain_with_clean_record()
    chain["prev"] = "not-a-hash"
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert "PREV_MALFORMED" in verdict["fail_reasons"]


def test_verify_non_dict_raises():
    with pytest.raises(sp.ChainError, match="VERIFY:CHAIN_MALFORMED"):
        sp.verify_receipts(["not", "a", "chain"])


def test_verify_production_admission_stays_not_evaluated():
    chain, _ = _chain_with_clean_record()
    chain["production_admission"] = "ADMITTED"
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert verdict["production_admission"] == "NOT_EVALUATED"


def test_verify_wall_ms_reported_never_gates():
    chain, _ = _chain_with_clean_record()
    verdict = sp.verify_receipts(chain)
    assert isinstance(verdict["wall_ms"], (int, float))
    assert verdict["decision"] == "VERIFIED"


def test_verify_rejects_records_without_list():
    chain, _ = _chain_with_clean_record()
    chain["records"] = {"not": "a list"}
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert "RECORDS_MALFORMED" in verdict["fail_reasons"]


def test_verify_shape_error_recorded_and_not_audited():
    chain, _ = _chain_with_clean_record()
    del chain["records"][0]["checkpoint"]
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert verdict["n_audited"] == 0
    assert any("RECORD_MISSING_FIELD:checkpoint" in r for r in verdict["fail_reasons"])


# --- synth fixtures --------------------------------------------------------


def test_synth_fixture_set_deterministic():
    assert sp.synth_fixture_set(SPEC_ALL) == sp.synth_fixture_set(SPEC_ALL)


def test_synth_all_flags_fixture_names():
    names = [name for name, _, _ in sp.synth_fixture_set(SPEC_ALL)]
    assert names == [
        "clean",
        "tampered",
        "rehash",
        "unanchored",
        "truncated",
        "genesis",
        "clean-run2",
    ]


def test_synth_no_fixtures_selected_raises():
    spec = {flag: False for flag in sp.SYNTH_SPEC_FLAGS}
    with pytest.raises(sp.ChainError, match="SYNTH:NO_FIXTURES_SELECTED"):
        sp.synth_fixture_set(spec)


def test_synth_fixture_verdicts_measured():
    expected = {
        "clean": {"ok": True, "depth": 3, "first_break": -1},
        "tampered": {"ok": False, "depth": 3, "first_break": 0},
        "rehash": {"ok": False, "depth": 3, "first_break": 3},
        "unanchored": {"ok": True, "depth": 3, "first_break": -1},
        "truncated": {"ok": False, "depth": 2, "first_break": 2},
        "genesis": {"ok": True, "depth": 0, "first_break": -1},
        "clean-run2": {"ok": True, "depth": 3, "first_break": -1},
    }
    for name, export, checkpoint in sp.synth_fixture_set(SPEC_ALL):
        record = sp.make_record("runs/%s/receipt.json" % name, export, checkpoint)
        assert record["recorded_verdict"] == expected[name], name
        assert sp.replay_record(record)["parity"] is True, name


def test_synth_truncated_prefix_is_valid_unanchored():
    for name, export, checkpoint in sp.synth_fixture_set(
        dict(SPEC_ALL, **{"truncated_prefix": False})
    ):
        if name != "clean":
            continue
        records = json.loads(export)
        prefix = json.dumps(records[:2], sort_keys=True, separators=(",", ":"), allow_nan=False)
        assert UnifiedReceiptChain.verify_json(prefix) == (True, 2, -1)


def test_build_synth_rundir_writes_canonical_files(tmp_path):
    records, relpaths = sp.build_synth_rundir(str(tmp_path), SPEC_MIN)
    assert len(records) == 1
    chain_path = tmp_path / "runs" / "clean" / "chain.json"
    ck_path = tmp_path / "runs" / "clean" / "checkpoint.json"
    assert chain_path.exists() and ck_path.exists()
    assert "runs/clean/chain.json" in relpaths
    assert "runs/clean/checkpoint.json" in relpaths
    rendered = json.loads(chain_path.read_text(encoding="utf-8"))
    assert rendered == json.loads(records[0]["chain_json"])


def test_synth_rundir_unanchored_writes_no_checkpoint(tmp_path):
    spec = dict(SPEC_MIN, **{"clean_chain": False, "unanchored_rehash_limit": True})
    records, relpaths = sp.build_synth_rundir(str(tmp_path), spec)
    assert records[0]["anchored"] is False
    assert not (tmp_path / "runs" / "unanchored" / "checkpoint.json").exists()


def test_synth_rundir_records_replay_parity(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), SPEC_ALL)
    for record in records:
        assert sp.replay_record(record)["parity"] is True


def test_synth_chain_round_trip_verified(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), SPEC_ALL)
    chain = sp.build_chain(records, SPEC_ALL)
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "VERIFIED"
    assert verdict["n_audited"] == len(records)


# --- probes ----------------------------------------------------------------


def test_probe_engines_measures_ten_controls():
    result = sp.probe_engines()
    assert result["n_total"] == 10
    names = [p["probe"] for p in result["probes"]]
    assert names[0] == "c1_emit_digest_determinism"
    assert names[-1] == "c10_checkpoint_contract"


def test_probe_engines_all_ok():
    result = sp.probe_engines()
    failures = [p for p in result["probes"] if not p["ok"]]
    assert failures == []
    assert result["all_ok"] is True
    assert result["n_ok"] == 10


def test_probe_engines_deterministic():
    assert sp.probe_engines() == sp.probe_engines()


def test_probe_machine_cpu_number_or_unavailable():
    cpu = sp.probe_machine()["cpu"]
    assert (isinstance(cpu, int) and cpu > 0) or cpu == "UNAVAILABLE"


def test_probe_machine_ram_number_or_unavailable():
    ram = sp.probe_machine()["ram"]
    assert (isinstance(ram, (int, float)) and ram > 0) or ram == "UNAVAILABLE"


# --- honesty labels + kernel mirrors ---------------------------------------


def test_labels_honesty_map():
    labels = sp.LABELS_HONESTY["labels"]
    assert labels["production_admission"].startswith("NOT_EVALUATED")
    assert "Conjecture 1" in labels["lambda_status"]
    assert labels["signature"] == (
        "UNSIGNED_HONEST: this module never signs; anything else fails closed"
    )
    assert "never a parameter" in labels["recorded_verdict"]
    assert "internal consistency only" in labels["unanchored_limit"]


def test_kernel_genesis_prev_is_64_zeros():
    assert KERNEL_GENESIS == "0" * 64
    assert sp.GENESIS == KERNEL_GENESIS


def test_kernel_tampered_export_fails_closed():
    export, _ = _clean_fixture()
    records = json.loads(export)
    records[0]["attrs"]["marker"] = 99
    tampered = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert UnifiedReceiptChain.verify_json(tampered) == (False, 3, 0)


def test_kernel_ts_is_unhashed_metadata():
    export, checkpoint = _clean_fixture()
    stripped = sp._strip_ts(export)
    assert "ts" not in stripped
    assert UnifiedReceiptChain.verify_json(stripped) == (True, 3, -1)
    anchored = UnifiedReceiptChain.verify_json(
        stripped, expected_head=checkpoint["head"], expected_depth=checkpoint["depth"]
    )
    assert anchored == (True, 3, -1)


def test_records_embed_inputs_so_replay_needs_no_filesystem(tmp_path):
    records, _ = sp.build_synth_rundir(str(tmp_path), SPEC_MIN)
    moved = copy.deepcopy(records[0])
    chain = sp.build_chain([moved], SPEC_MIN)
    verdict = sp.verify_receipts(chain)
    assert verdict["decision"] == "VERIFIED"
    assert "chain_json" in moved and "checkpoint" in moved
    assert os.path.exists(str(tmp_path))
