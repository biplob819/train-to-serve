# W0.1 run state

**Now:** done. Next node: N1.1 (CPU smoke: data prep, split, tiny-model training run).

## History
- 2026-12-05: spec written.
- 2026-12-05: owner set prereg thresholds; node started. Tests taken from inference-bench W0.1 after its verifier fixes (L-2).
- 2026-12-05: criteria gap found: the graph's W0.1 deliverable includes the data choice with licences, but criteria.md did not. Added to TS-00 with test_data_card_names_dataset_and_models_with_licences (fails until DATA_CARD is filled).
- 2026-12-05: data card filled; owner chose the dataset, models, held-out metric and promotion rule (D-2), now in prereg.
- 2026-12-05: verifier FAIL; fixed as L-5 (shared with all four repos). Re-check pending.
- 2026-12-05: re-checks FAIL x3 (conftest deselect, outcome-forcing conftest, pytest11 plugin) fixed as L-6, L-7, L-8; final re-check PASS.
- 2026-12-05: HAR-01, TS-00 green; converge PASS.
