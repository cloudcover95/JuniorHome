# Quant ledger — home / BitNet-mlx / JuniorAGI_SDK

One protocol-aligned quant ledger shape (`quant-ledger/1`) across
JuniorHome slot1, BitNet-mlx slot2, JuniorAGI_SDK slot16. Goldend
slot28 protocol consumed, never forked; registry 28/22 pin:live.

- Canonical: `junior_absmean` per-channel, Winsor-P95, strict integer
  deadband `2*|v|*n > sum(capped|v|)` milli, tie -> 0, float refused,
  gamma milli outside the trit vec. Gaia I2_S `0x24` internal,
  MS `0x49` export-only.
- Dial (dials197/tech199): `split_id` hard, embed tied|ternary|f16,
  gamma per_channel, quant junior, template_overlap 0, source share
  <= 500 milli, ece/scored floors, `close256-v1`. Deviations labelled
  (`gamma_per_tensor`, `stock_bitnet_no_winsor`,
  `float_embedding_tail`, `zero_guard_deviation`), never default.
- Bytes honest: tied/ternary `float_bytes=0`, f16 tail counted;
  `trit_bytes` packed. Desktop216 telemetry row from any record.
- Promotion acc-gated: loss improves AND acc beats majority AND acc
  within 10 milli of best. Baselines majority/unigram/persistence/
  template_copy. Final epoch never promoted on loss alone.
- Records close-linked (`prev` + close/close_256, sha256 record,
  trit256 candidate non-crypto), plane + masks + split carried,
  gate-320 tie photon-held, denominators honest in `verify()`.
- `align()` cross-repo: same split/dial/deviations or divergence
  named, never flipped. Custody overlap185/split198 stands; heldout
  not unseen; synthetic bench makes no accuracy claim.
- `JUNIOR_SVD=0`, flags false sealed incl. train, weights absent
  Track C, goldend bench not trained/future-proof. MIT stdlib pure
  no I/O; Apache/noncommercial culled, GPL operator separate;
  native after bit-exact parity + probe, absent `skip_absent`.
  Compliance not-responsible, descriptive/paper only.

Run: `python3 quant.py` · test: `python3 -m unittest test_quant`
