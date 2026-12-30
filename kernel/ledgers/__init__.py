# SPDX-License-Identifier: MIT
"""kernel.ledgers — active local ledgers for JuniorHome.
Run outputs (inference viewports, scorer runs, any
goldend-shaped payload) pool into append-only JSONL
ledgers inside the clone an end user spins up:
data/ledgers/{runs,lake,quant_feed,etched}.jsonl.
Stdlib only. No parquet, no cloud, no pulls."""
