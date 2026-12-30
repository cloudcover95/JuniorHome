# PURITY_GATE120 — synthetic data, ledger purity, MCE gate audit
Synthetic data: corpus5445 PURE — 5,445/5,445 records
file-derived (path+sha256); the 88 records containing the
word "synthetic" are real source files discussing synthetic
data. Synthetic surfaces all labelled at source: JEPA
synthetic_reproduce, jepa_train event=jepa_synthetic rows,
GEP synthetic (not-a-learned-claim), drive-sim, seeded mocks.
Unlabelled synthetic found: 0.
Ledger purity: shard ledger chains ok (corpus trainable,
wikitext trainable=false by missing shard1 — honest);
drive_deployments 32/32 verified_size_md5; chat ledger 51
rows = 50 numeric + 1 filename schema (pack119).
GUARD BUG FOUND + FIXED (root cause, supersedes the train
lane's schema guess): pack_delivery_guard PACK_RE matched
only .zip while the chain ships .tar.xz (118 both, 119 xz
only) -> highest_pack read 118; verify_drive_record also
hardcoded the .zip name. Both fixed; guard now ok=true,
highest 119, DRIVE_VERIFIED. _pack_num helper added for the
filename schema.
MCE gate: goldend gep_pipeline JuniorMCE surface
write_tools=[]; JuniorHome ports/osai/mce.py invokes all
contracts write_ledger=False (7 calls, 0 True);
brain/mce_contract.evaluate_mce_contract gates mesh/vault.
No MCE write path found.
Codified: goldend purity_gate120 (ecosystem 117, suite
510/510). Audit doc committed JuniorHome docs/audits/.
