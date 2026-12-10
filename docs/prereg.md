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

## Amendment 2: N4.1 LoRA vs QLoRA

The owner's answers to N4.1's open decisions (OD-1 to OD-10, specs/N4.1-lora-vs-qlora/spec.md), given in the question widget on 2026-12-10 at about 10:35Z, before any measured N4.1 run (D-18). The 5-point promotion rule and the 1-point repeat tolerance above are unchanged. Every measured N4.1 command refuses unless every slot is filled, the Methods, Model, QLoRA recipe, Global batch and Steps slots agree with the LoRA and QLoRA configs, the Full fine-tune slot names the probe config's model, and each criterion is one of the forms the report applies. The probe's single optimizer step is the builder's reading of "loaded for full training" (D-19), there for the pre-run review.

- **Methods**: LoRA and QLoRA, one 1,000-step run of each on one T4 (configs/train/lora_1gpu.yaml with `--prereg n41`, and configs/train/qlora_1gpu.yaml); a full fine-tune is not trained, only probed (see Full fine-tune)
- **Model**: Qwen/Qwen2.5-1.5B-Instruct at 989aa7980e4cf806f80c7fef2b1adb7bc71aa306, N2.1's model, for both methods
- **QLoRA recipe**: NF4, double quantization, fp16 compute dtype (the T4 has no bf16) and peft's prepare_model_for_kbit_training (the weights that are not 4-bit upcast to fp32); everything else, the optimizer included, is N2.1's
- **Global batch**: 16 (micro-batch 8 x accumulation 2 x 1 GPU), N2.1's
- **Steps**: 1,000 optimizer steps in each run
- **LoRA baseline**: re-measured in the same Kaggle session with N2.1's exact config (configs/train/lora_1gpu.yaml, `--prereg n41`); N2.1 run-a is reported as a cross-session check, not judged
- **Repeats**: one run of each method; no retries, and a relaunch is a new run id
- **Eval**: base, the LoRA adapter and the QLoRA adapter through one vLLM engine on the fp16 base in the same session, with N2.1's engine settings and decoding; the QLoRA adapter was trained against the NF4 base and is evaluated on the fp16 base, a limit the page states
- **Memory criterion**: reported, not judged
- **Speed criterion**: reported, not judged
- **Quality criterion**: QLoRA minus LoRA execution accuracy: 95% paired CI lower bound at least -2 points; QLoRA passes the promotion rule against base
- **Target loss**: the time and device-hours to the first step whose trailing 50-step mean training loss is at or below 0.2125 (N2.1 run-a's final loss plus 5%, N3.1's target), reported, not judged
- **Full fine-tune**: memory-fit probe only, reported as fits or does not fit with its peak memory, not judged: Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775 loaded for full training on one T4 (fp32 weights, every weight trainable, fp16 autocast and gradient checkpointing as in N2.1), one forward and backward pass on the longest training micro-batch (micro-batch 8, sequence length 512), then one AdamW step so the optimizer's state is allocated (configs/train/fullfit_0p5b.yaml); it fits if all three finish without a CUDA out-of-memory error; nothing is saved, and a full fine-tune run is later work
- **Kaggle hours**: one free Kaggle session on GPU T4 x2 (one GPU used), before the 2026-12-12 reset if the build and the pre-run review are done in time and `kaggle quota` covers the cap, otherwise first thing the next week: about 2.6-3.2 h expected, capped at 8.58 h by the step budgets

Amendment committed on: 2026-12-10, before any measured N4.1 run · the git SHA of this commit is the N4.1 prereg reference.

## Amendment 3: N5.1 promotion gate and multi-LoRA serving

The owner's answers to N5.1's open decisions (OD-1 to OD-13, specs/N5.1-promotion-multilora/spec.md), given in the question widget of the orchestrating session on 2026-12-10 at about 21:00Z, before any measured N5.1 run (D-23). The owner's words: "Accept all (Recommended)" for OD-1 to OD-10 and OD-12; "20%, at every level (Recommended)" for OD-11; "This week, after review (Recommended)" for OD-13. Each slot below is the recommended option those answers accept, as the orchestrator read them (the expansion is the orchestrator's reading, not the owner's words). The promotion rule and the 20% serving line above are unchanged. Every measured N5.1 step refuses unless every slot is filled, in a form t2s.serve.parse_amendment applies, and agreeing with configs/serve/multilora.yaml.

- **Candidates**: run-a (N2.1 run-a), run-2gpu (N3.1 run-2gpu), run-qlora (N4.1 run-qlora)
- **Bad adapter**: noise from run-a
- **Bad adapter kept**: recipe only, no weights zipped
- **Promotion rule**: the prereg's rule, each candidate and the bad adapter against the base pass of the same session and engine
- **Default rule**: highest execution accuracy among promoted
- **Adapters on Kaggle**: the N2.1, N3.1 and N4.1 kernels' saved outputs attached as inputs, each adapter checked by sha256 against its committed train summary; a private Kaggle dataset of the same zips if the outputs cannot be mounted (OD-5 b)
- **Setups**: base, single, multi, base-again
- **Served adapters**: single: run-a; multi: run-a, run-2gpu, run-qlora
- **Workload**: held-out prompts in committed order, 64 output tokens, greedy, ignore_eos
- **Concurrency levels**: 1, 4, 16
- **Requests and repeats**: 64 measured requests and 8 warm-up per level, 3 repeats
- **Latency metric**: e2e, p50 pooled over the repeats
- **Overhead threshold**: at most 20%
- **Threshold applies to**: every level
- **Failed requests**: a level with any failed request is invalid
- **Kaggle hours**: one free Kaggle session on GPU T4 x2, one GPU used, this week after the pre-run review is READY and `kaggle quota` covers the cap: about 1.1-1.7 h expected, capped at 5.92 h by the step budgets

Amendment committed on: 2026-12-11, before any measured N5.1 run · the git SHA of this commit is the N5.1 prereg reference.
