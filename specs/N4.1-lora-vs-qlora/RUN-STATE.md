# N4.1 run state

**Now:** building on the CPU. The owner's answers to OD-1 to OD-10 (spec.md) are not given yet; docs/prereg-n41-draft.md holds every slot as `OWNER TO SET`, and every measured N4.1 command refuses until the amendment is filled in docs/prereg.md. No Kaggle run, no tag, no push in this session.

## History
- 2026-12-10: node started from main at c0f8098 (N3.1 green). bitsandbytes 0.50.2's manylinux wheel read from PyPI (file list only, nothing run): it ships `libbitsandbytes_cuda130.so` with `sm_75` among its architecture strings.
- 2026-12-10: tests first, on 511f8c4. Seven new test files and tests/n41_helpers.py (101 cases by definition count, more with parameters). Five files cannot be collected, since `t2s.methods` and `t2s.land_n41` do not exist yet: test_n41_guards, test_n41_land, test_n41_methods, test_n41_methods_run and test_n41_pipeline. Of the 57 collected cases in test_n41_quant and test_n41_notebook, 55 fail. The 2 that pass are refusals the current `load_config` already gives for an unrelated reason: a `quant` block on a LoRA config (an unknown key) and `method: full` (only lora is built). Log: `ts-n41/tests-first.log` in the session scratchpad.
