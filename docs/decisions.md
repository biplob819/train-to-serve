# Decisions

<!-- One entry per decision, newest last. Read the last entry for the next number; never reuse one. -->

## D-1: Use Build Harness for this repository

**Date:** 2026-12-05 · **Decided by:** owner

**Context:** Agents repeat mistakes and drift without gates and memory.
**Decision:** Build node by node behind `node_start.py` and `node_converge.py`; record decisions here and lessons in `docs/lessons.md`.
**Strongest argument against:** The ceremony slows the first week.
**Why it loses:** Each gate is written once and then runs for free on every node.
**Reopen if:** The gates cost more time than the defects they catch.

## Owner-written decisions

The owner writes these entries himself, in his own words, once the evidence exists. Build sessions leave them alone and never draft them.

- [ ] why LoRA vs QLoRA vs full fine-tuning, with the measured memory and quality
- [ ] what FSDP / ZeRO shard, and why 2 GPUs fall short of 2x
- [ ] how multi-LoRA serving shares one base model, and what it costs
- [ ] why the promotion rule is set where it is
- [ ] what changes at 8 GPUs and at 70B parameters.
