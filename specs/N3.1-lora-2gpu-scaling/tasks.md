# N3.1 tasks

1. Spec, criteria, tasks, RUN-STATE; the prereg amendment draft (docs/prereg-n31-draft.md, every slot OWNER TO SET); `node_start.py N3.1 --mark-building` says GO.
2. Failing tests first (CPU, no network, gloo): launch plumbing (`t2s launch`), `base:` configs and the comparability check, world-size, visible-GPU, device and wrapper checks, DDP arguments, consumed-token counting and identical step tokens 1 vs 2 processes, per-rank records and GPU sampling, `t2s dist-check`, the scaling report and its tamper cases, the N3.1 prereg guard (each slot one at a time), the notebook, `t2s land --node N3.1`, the skip-until-results contract test.
3. Build: src/t2s/dist.py, train.py, gpu.py, guards.py, baseline.py, scaling.py, land_n31.py (land.py's zip code made reusable), cli.py; configs/train/lora_2gpu_ddp.yaml and lora_2gpu_fsdp.yaml; Makefile targets.
4. Kaggle notebook notebooks/kaggle/n31_lora_2gpu.ipynb, pinned to tag `t2s-n31-v1` (made locally after the owner's answers, D-15; a fresh pre-run review comes before any push or Kaggle run, and the tag moves only if that review changes something).
5. harness/mutate_n31.py: single-key mutations of the new guards and refusals in a scratch copy, counts recorded in RUN-STATE with the log they come from.
6. Decision D-14 (the builder's run design), changelog `[N3.1]`, docs/kaggle.md, TS-03 proof cell (row stays `building`).
7. `node_converge.py N3.1`; commits per step. Not in this session: the pre-run review (L-9), the push, the Kaggle run, landing, the verifier. Done after it: the owner's answers (D-15), the filled amendment, the local tag.
8. Fixes from the pre-run review of `t2s-n31-v1`, tests first: B1 (every process of an overrun step stopped, a bounded pipe wait; L-19), M1 (the clone outside /kaggle/working; L-20), minors 2, 3 and 5; minors 1, 6 and 7 noted in spec.md for the write-up; D-16 (the standing push go, and the pushes made without a go); the local tag moved; a fresh pre-run review next.
