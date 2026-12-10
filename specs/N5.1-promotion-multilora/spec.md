# N5.1: Promotion gate and multi-LoRA serving

## Problem
M5 of the Tech Spec, graph row N5.1: "Promotion rule blocks a bad adapter; multi-LoRA latency overhead measured with ibench". The PRD's goals 4 and 5: "Serve 2-3 LoRA adapters ... from one vLLM server with multi-LoRA. Measure the latency cost against serving the base model alone", and "A promotion rule (pre-registered) decides which adapter becomes the default; a regressed adapter is blocked". The PRD's Evals: "The promotion rule is tested with a deliberately bad adapter, which it must block." The Tech Spec's method: "Promotion rule (prereg) ... Tested with a deliberately corrupted adapter" and "Multi-LoRA serving: base alone vs base + 3 adapters under the same ibench workload; report the p50/p95 overhead."

docs/prereg.md already holds two of the owner's lines this node applies: the promotion rule (gain at least 5 points, 95% paired bootstrap CI excluding zero, valid-SQL drop at most 2 points) and "Multi-LoRA serving adds no more than 20% to p50 latency against the base model alone." Neither says which adapters, which bad adapter, which latency (end to end, first token, per token), at what concurrency, over how many requests and repeats, or what happens when one adapter passes and another passes by more. Those are the owner's open decisions below (OD-1 to OD-13). Every slot of the amendment that carries a threshold or a choice was `OWNER TO SET` in a draft (docs/prereg-n51-draft.md) until the owner answered (2026-12-10, D-23); the answers are docs/prereg.md's Amendment 3 and the draft is removed.

**Answered 2026-12-10 (D-23):** every recommended option (OD-1 to OD-10 and OD-12 a, OD-5 falling back to b), OD-11 20% at every level, OD-13 this week after review. The answers fill docs/prereg.md's Amendment 3; the draft is removed.

The hardware is Kaggle's GPU T4 x2 (one T4 used), as in N2.1 and N4.1. This session builds and tests everything up to a reviewed plan for one Kaggle run, on the CPU only. Nothing here runs on Kaggle or a GPU, pushes, tags or uploads.

## What N2.1 to N4.1 measured (the facts this builds on)
From results/n21 (tag `t2s-n21-v3`), results/n31 (`t2s-n31-v1`) and results/n41 (`t2s-n41-v1`):
- Six LoRA adapters of Qwen2.5-1.5B-Instruct at 989aa798, all rank 16, alpha 32, the same seven projections, 70.49 MB each (adapter_model.safetensors 73,911,112 bytes): N2.1 run-a and run-b, N3.1 run-2gpu (2-GPU DDP) and run-1gpu, N4.1 run-lora and run-qlora (trained on the NF4 base). Their sha256 are in the committed train summaries.
- Promotion against base on the held-out set (3,579 rows, vLLM 0.34.0, fp16, greedy): N2.1 run-a +8.02 points (CI 6.71-9.36), N4.1 run-lora +7.96 (6.65-9.30), run-qlora +7.26 (5.95-8.58); all promoted. N3.1's adapters were never evaluated (D-15, OD-7 a).
- vLLM 0.34.0 with `enable_lora` (max_loras 1, max_lora_rank 16) runs on the T4: the N2.1 and N4.1 eval passes and the vllm-smoke (a zero adapter changes nothing, a random one changes outputs). Pass times: base about 120 s, an adapter about 245 s for 3,579 prompts (offline batch, not a latency measurement).
- Where the adapters are: the N2.1, N3.1 and N4.1 Kaggle kernels' saved outputs (`n21_adapters.zip`, `n31_adapters.zip`, `n41_adapters.zip`), plus local copies of the N3.1 and N4.1 zips in ~/t2s-artifacts/ (sha256 946fc2bc… and 1751077b…). There is no local copy of n21_adapters.zip and its zip sha256 is not recorded; every adapter is checked by the sha256 of its adapter_model.safetensors against its committed train summary, which is the stronger check.

## Scope
Delivers capability TS-05. Built on the CPU in this session:

### 1. The promotion gate (`t2s gate`, src/t2s/gate.py)
Built on src/t2s/promote.py (the prereg's rule and its paired bootstrap, unchanged):
- **Inputs:** an eval folder with one pass per label (N2.1's layout: generations.jsonl, meta.json, predictions.jsonl, scores.json), a base label, the candidate labels, and the expected adapter sha256 of each candidate.
- **Integrity before any number** (a refusal, not a "not promoted"): every pass is present; every pass has the base's rows in the base's order and the base's exclusions; each pass's predictions are the extracted generations and its scores follow from its predictions (N4.1's `_eval_problems` checks, shared); one engine with one set of settings for every pass (engine, version, engine args, sampling); each candidate's meta `adapter_sha256` is the expected one, and base has none. A gate whose inputs fail any of these writes `gate.json` with `refused: true`, the problems, and no decision and no default.
- **Decision per candidate:** `promote.evaluate_promotion` against base (paired on the same rows, seed from the config), with gain, CI, valid-SQL drop and the failed checks.
- **Default:** the owner's default rule (OD-4) among the promoted candidates, or none when no candidate is promoted. A candidate the owner marked as the deliberately bad one (OD-2) can never be the default, even if the rule promotes it; the gate then says `blocked_bad: false` and the TS-05 criterion "blocks a bad adapter" fails, published as such.
- **Output:** `gate.json` (the decisions, the default, the bad adapter's decision, the expected and the recorded sha256 of each, the rule's constants) and `serve_default.json` (the default's label and sha256, or null), the only file the serving config reads its default from.
- **The deliberately bad adapter** (`t2s corrupt-adapter`): built from a good adapter's files by the owner's corruption (OD-2); the recommended one keeps every tensor's name, shape, dtype and Frobenius norm and replaces each LoRA B matrix with seeded Gaussian noise of the same norm, so the adapter loads and looks right to every structural check but carries none of the learned update. adapter_config.json is copied unchanged. It writes `bad_adapter.json` (source sha256, corruption, seed, the new sha256) next to the adapter. It refuses a source whose sha256 is not the expected one.
- **CPU demonstration on committed data** (the logical proof): the gate on the committed N2.1 passes (base vs run-a) and N4.1 passes (base vs run-lora, run-qlora) promotes them; the same passes with a deliberately bad candidate built from them (base's own predictions under another label, which has gain 0 and an interval touching zero; and a regressed pass derived from run-a by a documented, seeded flip of correct rows to wrong, which fails on gain) are blocked; a valid-SQL regression case is blocked on the guard. The corruption itself runs on the tiny CPU adapter (`t2s corrupt-adapter` on a peft adapter written by the CPU smoke), which shows it keeps names, shapes, dtypes and norms and changes the sha256.

### 2. Multi-LoRA serving latency (`t2s serve-bench`, `t2s serve-report`, src/t2s/serve.py)
- **ibench pinned to `v0.4.1`** (pyproject.toml: `ibench @ git+https://github.com/biplob819/inference-bench@v0.4.1`). It is the newest tag, and the code N5.1 uses (loadgen, schema, results, gpu, mock_server, workload) is byte-identical between v0.3.0 and v0.4.1 (`git diff --stat v0.3.0 v0.4.1` over those files is empty, and the dependency list is unchanged): v0.4.0 and v0.4.1 add only the SGLang start-check code (cli, n41*, prereg, server's SGLang branch, sweep_report), which N5.1 never calls. The vLLM branch of `ibench.server.engine_command` differs from v0.3.0 only in `check_extra_args`' new default argument. So the newest tag works and nothing older is safer.
- **What is reused from ibench, never copied** (CLAUDE.md): `ibench.server.EngineSpec`, `engine_command` and `EngineServer` (the vLLM process in its own process group, health check, stop), `ibench.loadgen.send_one`, `SAMPLING`, `StopRule` and `RequestRecord` (one streamed request, timed, never raising), `ibench.gpu.GpuSampler` and `default_reader` (1 Hz GPU samples), `ibench.results.write_raw` and `RUN_FIELDS` (raw run files), and `ibench.schema.validate` for the runs, requests and gpu_samples tables (the landing and the contract test validate every committed run against them).
- **One t2s addition, the mixed-adapter pool:** ibench's `closed_loop` sends every request to one model name. Multi-LoRA traffic has to spread over the adapters at a fixed concurrency, so `serve.mixed_closed_loop` keeps exactly `concurrency` requests in flight like ibench's pool and sends request i to `models[i % len(models)]` (round robin, recorded per request in `routes.jsonl`), through `ibench.loadgen.send_one`. With one model it gives the same requests in the same order as `closed_loop` (a test compares them). If ibench later takes a model per prompt, this is replaced by a pin bump.
- **Setups** (OD-6, recommended): `base` (vLLM without `--enable-lora`, every request to the base model), `single` (`--enable-lora --max-loras 1 --max-lora-rank 16`, one adapter loaded with `--lora-modules`, every request to it), `multi` (`--enable-lora --max-loras 3`, three adapters loaded, requests round robin), and `base-again` (base, after the others: drift check, reported, not judged). Each setup is its own engine start with ibench's EngineSpec (fp16, prefix caching off explicitly, `--generation-config vllm`, the model's revision, max_model_len and gpu_memory_utilization as in the eval). The LoRA flags go through `extra_args`, none of which ibench reserves.
- **Workload** (OD-7, recommended): the raw-template prompts (configs/task.yaml) of the first held-out rows in the committed order, the same prompts for every setup, with ibench's greedy SAMPLING (`ignore_eos: true`) and a fixed `max_tokens`, so every request decodes exactly the same number of tokens in every setup and only the serving path differs. Warm-up requests per level are discarded (ibench).
- **Levels, requests, repeats** (OD-8, OD-9): closed loop at fixed concurrency levels, the same requests per level and repeats in every setup.
- **Per-run record:** ibench raw files per run (`raw/<run_id>/run.json`, `requests.jsonl`, `gpu.jsonl`; run.json has exactly ibench's RUN_FIELDS, `cell` holds the setup and `engine_extra_args` the LoRA flags), plus t2s's `serve_runs.jsonl` (run_id, setup, concurrency, repeat, the adapters loaded with their sha256, the routing) and `routes.jsonl` per run. run.json's `simulated` is true against ibench's mock and false only for a measured vLLM run.
- **`t2s serve-report`** writes `serving.json`: for each setup and level, p50 and p95 of end-to-end latency, time to first token and time per output token over the ok requests of its repeats (pooled, OD-10), the request and failure counts, and output tokens/s; for single, multi and base-again against base, the overhead `p50_setup / p50_base - 1` per metric and level; the verdict per the owner's threshold, metric and levels (OD-10, OD-11); the drift check (base-again against base). A level with a failed request, or a run whose output tokens differ from the requested `max_tokens`, is `invalid` with the reason and gives no verdict (OD-12). The report is recomputed from the raw files by the landing and by the contract test.
- **Serving config** `configs/serve/multilora.yaml` (the Tech Spec's file): the model and revision, the engine settings, the setups and their adapters (by label and committed sha256), the workload, levels, requests and repeats. Its values are the recommended options; the guard refuses a measured run until the amendment's slots agree with them.

### 3. Adapters on Kaggle without committing weights
The N3.1 and N4.1 notebooks never needed old adapters: each trained its own in the session. N5.1 needs the earlier nodes' adapters. Options (OD-5):
- **(a) Recommended: the earlier kernels' saved output as the notebook's input.** Kaggle lets a notebook attach another notebook's output as a data source (`kernel_sources` in kernel-metadata.json, or Add Data > Notebook Output in the editor); it is mounted read-only under /kaggle/input. The three kernels (biplob819/train-to-serve-n21-lora-1gpu, -n31-lora-2gpu, -n41-lora-vs-qlora) are the owner's, private, and their saved outputs hold the adapter zips. Nothing is uploaded and nothing new is published. **Orchestrator step:** when pushing the N5.1 kernel, add those three slugs to `kernel_sources` in its kernel-metadata.json (alongside `enable_gpu: true`, `enable_internet: true`, the T4 x2 accelerator and `is_private: true`).
- (b) A private Kaggle dataset of the three zips, uploaded by the orchestrator (`kaggle datasets create` from ~/t2s-artifacts, after downloading n21_adapters.zip with `kaggle kernels output`), attached with `dataset_sources`. More steps and a second copy of the weights on Kaggle; the fallback if (a) cannot mount the outputs.
- (c) Retrain the three adapters in the notebook: about 3.3 h more (N2.1 62 min, N3.1 2-GPU 71 min, N4.1 QLoRA 82 min) and new adapters that are not the evaluated ones. Not recommended.

Either (a) or (b) ends at the same files: `t2s adapters-fetch --search /kaggle/input` finds each candidate's adapter by its path inside its node's zip (`run-a/adapter/` in n21_adapters.zip, and so on) or already extracted (the N2.1 and N3.1 kernels' saved outputs hold the unpacked adapter folders as well as the zips, so a copy found twice is checked copy by copy, zips first, and the first with the committed sha256 is kept), extracts only adapter_model.safetensors, adapter_config.json and README.md through land.py's zip rules (no absolute or `..` paths, no links, size caps), and refuses unless the sha256 of each adapter_model.safetensors is the committed train summary's at the tag, and adapter_config.json names the base model, rank 16 and the seven targets. It writes `adapters.json` (label, node, source path, sha256 expected and found, sizes). The adapters go to /kaggle/working/n51/adapters (Kaggle's saved output, by design, never git). Nothing is pinned to a zip sha256 that is not recorded.

### 4. Measured-run guard (`guards.n51_prereg_problems`)
A measured N5.1 step (`generate --prereg n51`, `gate`, `corrupt-adapter`, `adapters-fetch` and `serve-bench` on a `simulated: false` config, `serve-report`) refuses unless docs/prereg.md passes N2.1's check and holds "## Amendment 3: N5.1 promotion gate and multi-LoRA serving" with each slot present and filled (`OWNER TO SET` is unfilled), and the slots that set numbers agree with configs/serve/multilora.yaml (candidates and served adapters by label, setups, max_tokens, levels, requests, warm-up and repeats, the latency metric, the threshold in the form the report applies, the levels it applies to). Until the owner answered, the amendment was a draft (docs/prereg-n51-draft.md) outside docs/prereg.md, so docs/prereg.md stayed filled for every other node (N4.1's pattern); it is now Amendment 3 (D-23).

### 5. Kaggle notebook (notebooks/kaggle/n51_promote_serve.ipynb)
N4.1's helpers cell with N3.1's step runner word for word (a test compares the shared functions' syntax trees with the N3.1 notebook's): per-step budgets, SIGTERM then SIGKILL to every process a step started, processes known by PID and start time, the bounded pipe wait, the clone in /tmp/t2s-clone (L-20), the prereg sha256 check before any install, `OMP_NUM_THREADS=1`, the CPU count from `os.cpu_count()` and the affinity (L-21), the FAILED banner and the zip always written. Every step goes through `measured()`: a failure skips every later step (N4.1's `measured_after_failure` is not used; no N5.1 step runs after an earlier failure). `CUDA_VISIBLE_DEVICES=0`. The steps:

| Step | What |
| --- | --- |
| setup | clone at TAG, prereg sha256, t2s `--no-deps` (D-3), N2.1's vLLM venv with t2s `--no-deps` and ibench at the pinned tag with its own dependencies, `t2s peft-check` in the venv |
| vllm-smoke | N2.1's smoke (LoRA on), published as results/n51/smoke.json |
| prep | the committed held-out set (data hash must match) |
| adapters | `t2s adapters-fetch` from /kaggle/input, every sha256 checked |
| corrupt | `t2s corrupt-adapter` from the OD-2 source, its sha256 checked first |
| generate | base, each candidate and the bad adapter through one vLLM engine (`t2s generate --prereg n51`) |
| gate | `t2s gate`: scores, decisions, default, gate.json |
| bench-base, bench-single, bench-multi, bench-base-again | `t2s serve-bench --setup <s>`: one engine start each, ibench raw runs written as each repeat finishes |
| serve-report | serving.json |
| package | n51_results.zip (no weights; `guards.bundle`), plus `n51_bad_adapter.zip` only if the owner wants it kept (OD-3) |

`PREREG_SHA256` pins the committed docs/prereg.md with the owner's Amendment 3 (D-23, sha256 915d9903…); setup refuses any other prereg before installing anything. TAG is `t2s-n51-v1`, made only after a READY pre-run review.

### 6. Landing (`t2s land ZIP --node N5.1`, src/t2s/land_n51.py)
D-10's zip rules with N5.1's layout, land_n31/land_n41's provenance from the tag (the configs, the prereg and the committed train summaries at the tag), a failed step lands partial (nothing a later step writes), and it recomputes gate.json and serving.json from the landed files and validates every raw run against ibench's schemas. It drafts the compute-log row and never commits.

## The metrics (precise)
- **Latency per request** (ibench's RequestRecord, client side): `e2e_ms` from send to the end of the stream; `ttft_ms` to the first text chunk; `tpot_ms` = (last chunk − first chunk) / (output tokens − 1).
- **p50 / p95 of a setup at a level:** the median and 95th percentile (ibench's `statistics.quantiles(n=20, method="inclusive")` for p95; `statistics.median` for p50) over every ok request of every repeat of that setup and level (pooled, OD-10 recommended).
- **Overhead** of setup S at level c and metric m: `p50_m(S, c) / p50_m(base, c) − 1` (0.20 is 20%). p95 overhead is reported the same way, not judged.
- **Throughput:** output tokens / (last request end − first request start) per run, mean over repeats; reported.
- **Gate:** promote.evaluate_promotion (10,000 resamples, the config's eval seed), per candidate against the same session's base pass.
- **Per-request and per-run metrics on failure (L-15):** a failed request has no latency (NaN in ibench) and is counted, never dropped silently; a level with any failed request is invalid (OD-12 recommended); a run stopped early (ibench StopRule: 3 failures in a row, the deadline, a dead engine) is recorded with its stop reason and makes its level invalid; a missing setup makes the report raise (nothing is extrapolated). An adapter pass that fails in generate leaves the gate without that candidate: the gate refuses (missing pass), published as refused.

## Estimates for the owner (labelled estimates, not measurements)
- **Decode speed.** Qwen2.5-1.5B in fp16 is about 3.1 GB of weights; a T4 reads about 320 GB/s, so one decode step at concurrency 1 takes at least about 10 ms. With vLLM's overheads, assume 15-25 ms per token at concurrency 1 for base. vLLM's LoRA path (punica-style kernels, Triton on sm75) adds two small matmuls per projection per token; published vLLM numbers put the multi-LoRA decode overhead between a few percent and tens of percent, larger at low concurrency on small models, where the base matmuls are small. On a T4 it is not known; that is what the run measures.
- **Bench time** with the recommended plan (64 output tokens, levels 1, 4 and 16, 64 measured + 8 warm-up requests per level, 3 repeats, 4 setups): at concurrency 1 a request is about 1.0-2.0 s, so about 3.5-7 min per repeat set; levels 4 and 16 add about 1.5-3 min; an engine start with CUDA graph capture is about 1.5-3 min (N2.1's smoke engine start: about 2 min including the download). About 7-12 min per setup, 28-48 min for four.
- **Gate passes:** 5 passes in one engine (base, three candidates, the bad adapter): about 2 + 4 x 4.1 = 18.5 min plus the engine start, from N2.1's and N4.1's pass times. A noise adapter may generate to the 256-token cap on many rows, so its pass could take up to about 2x a normal adapter's (8 min).

## Run plan and Kaggle GPU hours (recommended options)
One saved Kaggle version on GPU T4 x2, one GPU used.

| Step | Budget (min) | Expected (min) |
| --- | --- | --- |
| setup (clone, t2s, vLLM venv, ibench in the venv, peft-check) | 25 | 3-5 (N4.1: 3.3, with bitsandbytes and quant-check) |
| vllm-smoke | 25 | 3-4 (N4.1: 3.14) |
| prep | 15 | 1 (N4.1: 0.66) |
| adapters (find, extract, sha256 of 3 adapters) | 10 | 1-2 |
| corrupt | 10 | under 1 |
| generate (5 passes, one engine) | 75 | 20-25 (N4.1: 12.62 for 3 passes; a noise adapter may take longer) |
| gate (score 5 passes, decisions) | 20 | 1-2 (N4.1's report: 0.56 for 3 passes) |
| bench-base | 40 | 7-12 |
| bench-single | 40 | 7-12 |
| bench-multi | 40 | 7-12 |
| bench-base-again | 40 | 7-12 |
| serve-report | 10 | under 1 |
| package | 5 | under 1 |
| **Total** | **355 min = 5.92 h (the cap)** | **about 66-101 min = 1.1-1.7 h** |

- **Worst case: 5.92 h**, the sum of the step budgets, reached only if every step runs to its kill. Each bench step also passes its budget minus 3 min to ibench's StopRule as a deadline, so a slow bench stops sending, writes what it measured and lands invalid rather than being killed with nothing written.
- **Realistic bad case:** LoRA setups twice as slow as base and the noise adapter's pass at the cap length: about 2.3 h.
- **Changes by option:** OD-1 (b) all six adapters as candidates: +12-17 min (three more passes). OD-6 without base-again: −7-12 min, −40 min cap. OD-8 (b) levels 1, 2, 4, 8, 16, 32: +8-15 min per setup. OD-9 (b) 128 output tokens: about +60% bench time. OD-5 (c) retraining: +3.3 h expected, about +9 h cap.
- **Quota:** the orchestrator checks `kaggle quota` before the push; the run needs the 5.92 h cap free.

## Only the GPU will show (for the pre-run reviewer)
- That vLLM 0.34.0's OpenAI server on the T4 accepts `--enable-lora --max-loras 3 --max-lora-rank 16 --lora-modules ...` and captures CUDA graphs with LoRA on (the offline engine did with max_loras 1).
- That the kernel outputs mount under /kaggle/input with the zips as files (not unpacked) when attached as `kernel_sources`; `adapters-fetch` accepts either form, and refuses on any sha256 mismatch.
- That ibench v0.4.1 installs in the vLLM venv with its own dependencies (pandas 3.1.2 or later, pandera, pyarrow, aiohttp, httpx) without replacing vLLM's torch (it has no torch dependency), and that its `--generation-config vllm` and `--no-enable-prefix-caching` are what vLLM 0.34.0's server takes.
- The noise adapter's outputs: if it degenerates to the token cap on most rows, its pass is longer (budgeted).
- The real overhead numbers, and whether fixed-length decoding (`ignore_eos`) with an adapter behaves like base under CUDA graphs.

## Slot forms (how the guard and the report read Amendment 3)
- **Candidates**: the labels, each `<label> (N<x>.1 <run>)`, comma separated; they must equal configs/serve/multilora.yaml's `gate.candidates` (by label). Labels: `run-a` (N2.1), `run-b` (N2.1), `run-2gpu` (N3.1), `run-1gpu` (N3.1), `run-lora` (N4.1), `run-qlora` (N4.1).
- **Bad adapter**: `noise from <label>` (B matrices replaced by seeded noise of the same norm), `negated from <label>` (every B matrix times -1) or `scaled <k>x from <label>`; the label must be a candidate's and the config's `gate.bad.source`.
- **Default rule**: `highest execution accuracy among promoted`, `highest CI lower bound among promoted`, or `named: <label>` (the owner names it; the gate only vetoes).
- **Setups**: the setup names, comma separated, from `base`, `single`, `multi`, `base-again`; `base` and `multi` are required.
- **Served adapters**: `single: <label>; multi: <label>, <label>, <label>`.
- **Workload**: must say `held-out prompts` and name the config's `max_tokens` (the first number followed by `output tokens`).
- **Concurrency levels**: the integers, comma separated; must equal the config's `levels`.
- **Requests and repeats**: `<n> measured requests and <w> warm-up per level, <r> repeats`; must equal the config.
- **Latency metric**: `e2e`, `ttft` or `tpot` (p50).
- **Overhead threshold**: `at most N%` (N a number); the prereg's base line says 20.
- **Threshold applies to**: `every level` or `levels <list>` (a subset of the config's levels).
- **Failed requests**: `a level with any failed request is invalid` or `failed requests are reported and excluded`.
- **Promotion rule** and **Kaggle hours**: free text, required filled.

## Open owner decisions
None is decided by the builder. Each has the builder's recommendation. The owner answered on 2026-12-10 (D-23, word for word): the answers filled the draft's slots, which moved into docs/prereg.md as "## Amendment 3", and the draft is removed (N4.1's pattern).

- **OD-1 Candidates for the gate.** (a) N2.1 run-a, N3.1 run-2gpu, N4.1 run-qlora: one per training setup (1-GPU LoRA, 2-GPU DDP LoRA, 1-GPU QLoRA), each evaluated again in the N5.1 session against a fresh base pass in one engine; run-2gpu gets its first eval. (b) All six adapters (+3 passes, +12-17 min). (c) Only the three already evaluated ones (run-a, run-lora, run-qlora). *Recommended: (a).* Three adapters is the PRD's "2-3 adapters", each from a different training path, and the same three are served in multi.
- **OD-2 The deliberately bad adapter.** (a) Noise: run-a's adapter with every LoRA B matrix replaced by seeded Gaussian noise (seed 0) of the same Frobenius norm, A unchanged; it loads and passes every structural check and carries none of the learned update. (b) Negated: every B times -1 (the learned update reversed). (c) Scaled: every B times k (an over-strong update; k set by the owner). *Recommended: (a).* It is a corrupted adapter that looks right to every check except quality, which is what a gate must catch; (b) may not regress enough to say anything about the rule, and (c) mostly tests degeneration.
- **OD-3 Keep the bad adapter's weights?** (a) No: only its recipe (source sha256, corruption, seed, new sha256) is published; the notebook leaves the files in its saved output and zips nothing. (b) Also zip it for the owner (outside git). *Recommended: (a).* The recipe rebuilds it exactly from run-a.
- **OD-4 Default rule.** (a) The promoted candidate with the highest execution accuracy. (b) The promoted candidate with the highest lower CI bound of its gain. (c) Named by the owner now; the gate only vetoes it. *Recommended: (a).* It is the PRD's question ("which adapter becomes the default") with the rule already set as the bar; (b) favours the steadiest gain, which with paired CIs of about ±1.3 points on 3,579 rows mostly tracks (a).
- **OD-5 How the adapters reach Kaggle.** (a) Earlier kernels' outputs as inputs (`kernel_sources`): orchestrator step only, no upload. (b) A private Kaggle dataset uploaded by the orchestrator. (c) Retrain in the notebook (+3.3 h). *Recommended: (a), falling back to (b).*
- **OD-6 Serving setups.** (a) base, single, multi (three adapters), base-again (drift check, reported). (b) As (a) without base-again. (c) As (a) plus base requests on the LoRA-enabled engine (the cost of `--enable-lora` alone, +7-12 min). *Recommended: (a).* The PRD's comparison is base vs multi; single separates "LoRA on" from "several adapters"; base-again shows whether the GPU drifted (N4.1 saw an 8% cross-session difference).
- **OD-7 Workload.** (a) The held-out prompts (raw template) of the first rows in committed order, fixed 64 output tokens (`ignore_eos`). (b) ibench's synthetic v1 cell prompts. *Recommended: (a).* They are this task's real prompts (their lengths are real), and fixed-length decoding makes every setup do the same token work.
- **OD-8 Concurrency levels.** (a) 1, 4, 16. (b) 1, 2, 4, 8, 16, 32 (+8-15 min per setup). *Recommended: (a).* Low, mid and high for a 1.5B model on one T4.
- **OD-9 Requests and repeats.** (a) 64 measured and 8 warm-up requests per level, 3 repeats, 64 output tokens. (b) As (a) with 128 output tokens (+60% bench time). (c) 128 measured requests, 3 repeats. *Recommended: (a).* 192 requests per level for a p50; SQL answers average about 30 tokens, so 64 covers them with room for per-token timing.
- **OD-10 Latency metric and aggregation.** (a) End-to-end p50 per request, pooled over the repeats; TTFT and TPOT p50 and every p95 reported, not judged. (b) TPOT p50 (the per-token cost LoRA adds). (c) TTFT p50. *Recommended: (a).* The prereg's line says "p50 latency"; end to end is what a user waits for.
- **OD-11 Threshold and where it applies.** The threshold: *the prereg's base line says 20%*; the amendment slot is `OWNER TO SET` so the owner confirms or changes it for this run. Where: (a) every level must pass; (b) concurrency 1 only; (c) the highest level only. *Recommended: keep 20% and (a).* A pass at every level is the claim the PRD makes ("no more than 20%"); the per-level numbers are published either way.
- **OD-12 Failed requests.** (a) A level with any failed request is invalid (no verdict at that level; the overall verdict then cannot be PASS). (b) Failed requests are counted, excluded from the percentiles, and reported. *Recommended: (a).* A server that drops requests under LoRA must not pass on the ones it answered.
- **OD-13 When.** (a) One free Kaggle session as soon as the pre-run review is READY and `kaggle quota` covers the 5.92 h cap (expected 1.1-1.7 h). (b) After inference-bench's sessions this week. *Recommended: (a).* The orchestrator schedules it against `kaggle quota`.

## Rejected alternatives
- Running `ibench bench` itself for each setup: it checks inference-bench's own prereg and plan (`--repo-root`, the sweep plan), sends one model name per run, and records nothing about adapters; t2s uses ibench's parts instead (engine, request, sampler, raw files, schemas), which is the shared-library rule's intent.
- Measuring latency with the offline `LLM` engine (as the eval does): batch generation is not serving latency, and the PRD asks for a server.
- Judging the gate on the committed N2.1/N4.1 passes only: they come from two sessions and engines; the gate pairs each candidate with the base pass of its own session, so the measured gate runs on one engine in one session. The committed passes are the CPU demonstration.
- Two GPUs (bench on one, eval on the other): the 4 vCPUs are shared, so the loadgen's timing would compete with the eval's scoring.

## Sources (read 2026-12-11)
- inference-bench at tags v0.3.0 and v0.4.1 (`git show`, `git diff --stat`): src/ibench/{loadgen,server,gpu,results,schema,mock_server}.py.
- train-to-serve: src/t2s/promote.py, methods.py, generate.py, guards.py, land_n41.py; results/n21, n31, n41; the N2.1, N3.1 and N4.1 RUN-STATEs (adapter sha256 and where the zips are).
- vLLM 0.34.0 OpenAI server flags `--enable-lora`, `--max-loras`, `--max-lora-rank`, `--lora-modules name=path` (vLLM's LoRA documentation, docs.vllm.ai "LoRA Adapters"); the request's `model` field selects an adapter by its name.
- Kaggle: notebook output as a data source (`kernel_sources` in kernel-metadata.json, Kaggle API documentation "Kernel Metadata").
