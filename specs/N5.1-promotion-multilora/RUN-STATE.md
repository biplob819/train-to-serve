# N5.1 run state

**Now:** building on the CPU (node started from main at 3cb326d, N3.1 and N4.1 green). Nothing has run on Kaggle or a GPU. The amendment is a draft (docs/prereg-n51-draft.md, every choice and threshold slot OWNER TO SET); the owner's answers to OD-1 to OD-13 (spec.md) come next, then the tag and a pre-run review.

## History
- 2026-12-11: node started (`node_start.py N5.1 --mark-building`: GO; changed-tests baseline 3cb326d). Baseline suite before any N5.1 change: 1686 passed in 243.9 s (pytest), 4:04.6 wall (M2). ibench tags read from the local inference-bench clone: v0.4.1 is the newest; `git diff --stat v0.3.0 v0.4.1` over src/ibench/{loadgen,schema,results,gpu,mock_server,workload}.py is empty, and pyproject.toml differs only in the version.
