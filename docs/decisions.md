# Decisions

<!-- One entry per decision, newest last. Read the last entry for the next number; never reuse one. -->

## D-1: Use Build Harness for this repository

**Date:** 2026-12-05 · **Decided by:** owner

**Context:** Agents repeat mistakes and drift without gates and memory.
**Decision:** Build node by node behind `node_start.py` and `node_converge.py`; record decisions here and lessons in `docs/lessons.md`.
**Strongest argument against:** The ceremony slows the first week.
**Why it loses:** Each gate is written once and then runs for free on every node.
**Reopen if:** The gates cost more time than the defects they catch.

## D-2: Data choice, held-out metric and promotion rule (owner, 2026-12-05)

**Date:** 2026-12-05 · **Decided by:** the owner, each item chosen in session on 2026-12-05 from a shortlist with licences checked that day

**Decision:**
- Dataset: gretelai/synthetic_text_to_sql (Apache-2.0).
- Base models: Qwen2.5-1.5B-Instruct as the main model, and Qwen2.5-0.5B-Instruct for scaling runs and the full fine-tune (both Apache-2.0).
- Held-out metric: execution accuracy on the test split, filtered to rows whose gold SQL runs in SQLite.
- Promotion rule: a gain of at least 5 points, with a 95% paired bootstrap CI that excludes zero, and a valid-SQL guard (no more than a 2-point drop).
- Seeded rerun tolerance: 1 point.
- All of this was added to docs/prereg.md before any measured run.
**Strongest argument against:** The synthetic dataset may be easier than Spider, so the gain may look larger than it would on a standard benchmark.
**Why it loses:** Spider is likely in Qwen's pretraining data, which would make any gain untrustworthy. It is also share-alike. A synthetic set gives a clean held-out split, and the page says the data is synthetic.
**Reopen if:** the base model's zero-shot execution accuracy on the filtered test set is above 90%, which would leave no room for a 5-point gain.

## Owner-written decisions

The owner writes these entries himself, in his own words, once the evidence exists. Build sessions leave them alone and never draft them.

- [ ] why LoRA vs QLoRA vs full fine-tuning, with the measured memory and quality
- [ ] what FSDP / ZeRO shard, and why 2 GPUs fall short of 2x
- [ ] how multi-LoRA serving shares one base model, and what it costs
- [ ] why the promotion rule is set where it is
- [ ] what changes at 8 GPUs and at 70B parameters.
