# Pre-registration

Written and committed before the first measured run. Values are filled by the owner; the build does not start measured runs until every threshold below is a number.

- 2-GPU scaling efficiency of at least 70% of ideal (or the page explains why not).
- The tuned adapter beats the base model by at least 5 points (0-100) on the held-out metric.
- Multi-LoRA serving adds no more than 20% to p50 latency against the base model alone.
- A seeded rerun reproduces the final held-out metric within 1 point (0-100).
- Held-out metric: execution accuracy (0-100) on the gretelai/synthetic_text_to_sql test split, filtered to rows whose gold SQL runs in SQLite, minus query rows whose gold result is empty or all-NULL (D-7), minus data-changing rows whose gold SQL leaves the database unchanged (D-8); the other data-changing and schema-changing rows stay, scored by the database's end state (D-6).
- Promotion rule: an adapter becomes default only if its gain over the base is at least 5 points, the 95% paired bootstrap confidence interval of the gain excludes zero, and the share of outputs that parse as valid SQLite (prepare against the row's schema, D-6) drops no more than 2 points below the base.
- If a threshold fails, the page says so.

Committed on: 2026-12-05 (repeatability, held-out metric and promotion lines added by the owner 2026-12-05, before any measured run; held-out filter narrowed by the owner, D-7, 2026-12-05, and D-8, 2026-12-06, before any measured run) · git SHA of this commit is the prereg reference.

## Amendment 1: N3.1 2-GPU scaling

The owner's answers to N3.1's open decisions (OD-1 to OD-10, specs/N3.1-lora-2gpu-scaling/spec.md), given in session on 2026-12-09 before any measured N3.1 run (D-15). The 70% threshold above is unchanged; these slots say which run, rate and settings it applies to. Every measured N3.1 command refuses unless every slot is filled and the Strategy, Model, Global batch and Steps slots agree with the run's configs.

- **Strategy**: DDP only: one 2-GPU run with PyTorch DistributedDataParallel, one process per GPU (configs/train/lora_2gpu_ddp.yaml)
- **Model**: Qwen/Qwen2.5-1.5B-Instruct, N2.1's model (D-2 amended for N3.1, D-15)
- **Global batch**: 16 (micro-batch 8 x accumulation 1 x 2 GPUs, against N2.1's 8 x 2 x 1 GPU: the same micro-batches step for step)
- **Steps**: 1,000 optimizer steps in each run
- **Baseline**: the 1-GPU rate re-measured in the same Kaggle session with N2.1's exact config (configs/train/lora_1gpu.yaml, `--prereg n31`); N2.1 run-a is reported as a cross-session check, not judged
- **Repeats**: one 2-GPU run and one 1-GPU run; no retries, and a relaunch is a new run id
- **Threshold applies to**: the steady-state scaling efficiency E = R_2 / (2 x R_1) of the DDP run, steps 26 to 1,000, same session, same global batch and steps; PASS at 70% or more, FAIL below, published either way
- **Quality check**: none in N3.1; the 2-GPU adapter is not evaluated here and is kept outside git for N5.1
- **Target loss**: the time and device-hours to the first step whose trailing 50-step mean training loss is at or below 0.2125 (N2.1 run-a's final 0.2024 plus 5%), reported, not judged
- **Kaggle hours**: one free Kaggle session on GPU T4 x2, run before 2026-12-12: about 1.9 h expected, capped at 6.25 h by the step budgets

Amendment committed on: 2026-12-09, before any measured N3.1 run · the git SHA of this commit is the N3.1 prereg reference.
