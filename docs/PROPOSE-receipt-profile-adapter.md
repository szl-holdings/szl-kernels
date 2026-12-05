# PROPOSE: szl-governed-receipt-profile/v1 adapter design

- **Status:** PROPOSE-ONLY design document. No runtime code, schema, or verifier changes in this PR. Stays OPEN for owner adjudication.
- **Profile:** szl-governed-receipt-profile/v1, hosted at governed-receipt-spec docs/szl-receipt-v1-profile.md (PR #66, squash tip 126a16e370447cd43828c424cfc51f011f4f38a0).
- **Design provenance:** OUROBOROS lane-C Kimi advisory nonces DPASSC1-DESIGN-7a4e19 (unified design), DPASSC2R-RECONCILE-4d9f2a (reconciliation ruling: profile over format), DPASSC3-ADAPTERS-8c21e7 (this adapter design). Receipts in SZLHOLDINGS/wave-logs mesh/2026-12-04/ouroboros/lane-c-*/.
- **No deployment witness:** nothing here claims this adapter is deployed, signed, trusted, or executed. Qualification, when it exists, is replay of the complete pinned fixture matrix per profile section 10.

## Adapter scope

Propose-only adapter mapping build/torch-universal/szl_kernels/_chain.py op/ts/attrs and tensor fingerprints into DSSE receipt bindings.

## Non-goals

- No runtime code, kernel dispatch, or tensor computation changes.
- No deployment witness, signer trust, or zero-knowledge claim (0,11).
- No re-derivation of runtime digest or new wire format (3,13).
- No SHA3 migration or silent rehash of legacy commitments (4).

## Design (proposed)

- Define adapter functions payload_for_append(op,ts,attrs,fingerprints), bind_receipt(envelope), and verify_binding(receipt) as design signatures only.
- Use data shape {op,ts,attrs,tensor_fingerprints:[{name,shape,dtype,sha256}]}; hash exact resolved tensor bytes, never display strings (9.2).
- Bind the encoded payload to DSSE and require sha256(PAE)==envelope._pae_sha256; preserve prev, genesis zeros, and seq increments (3).
- Keep runtime digest opaque; adapter checks only externally reproducible payload, PAE, and chain relations (3).
- Report integrity-only without a key, signature-verified only after pinned ECDSA P-256 verification, and honest SKIP otherwise (5).
- Label fingerprints MEASURED only when directly observed; caller metadata is CALLER_DECLARED and absent data is UNAVAILABLE with reason (9.1).
- Optional freshness carries revision, source_tip, recomputed artifact_sha256, observed_at, and valid_until; mismatch yields STALE (9.2).
- Reject NaN and Infinity in adapter-owned attrs at emission and ingestion; use null plus UNAVAILABLE, never numeric sentinels (9.4).
- Qualification records verifier, schema, fixture revisions, key mode, and all executed checks; partial fixture runs do not qualify (10).

## Test plan (proposed conformance vectors)

- Fixture: signed and unsigned op/ts/attrs receipts with expected PASS or SKIP, never implied authentication (5,12).
- Fixture: altered tensor bytes, fingerprint, PAE, bad prev, bad seq, and reordered chain must fail closed (3,12).
- Fixture: duplicate keys, malformed JSON, NaN, and Infinity are rejected; null plus UNAVAILABLE is accepted (3,9.4).
- Fixture: stale source_tip and mismatched artifact hash yield STALE or UNAVAILABLE, never FRESH (9.2).
- Replay the complete pinned fixture matrix and assert qualification metadata is complete (10,12).

## Migration note

Legacy _chain.py receipts remain valid under their existing SHA-256 commitments; adapter bindings are additive and never rehash stored bytes (3,4,9).

## Cross-repo note

All five designs are PROPOSE-ONLY under section 11: owner adjudication is required, no runtime changes or deployment witnesses are claimed, and qualification uses only the complete pinned offline fixture replay (10).
