# N5.1 run state

**Now:** the measured run is landed in results/n51 by `t2s land --node N5.1`, with every landing check passing. The checks: tag `t2s-n51-v1` at a839e74, prereg sha256 915d9903…, adapters.json against the train summaries at the tag, bad_adapter.json against the config's recipe, the five eval passes on the 3,579-row held-out set, gate.json and serve_default.json recomputed, all 36 raw runs through ibench's schemas as measured vLLM runs on a T4, and serving.json recomputed. The run itself: Kaggle free tier, kernel biplob819/train-to-serve-n51-promote-serve version 1, pushed 2026-12-10T21:37:01Z, finished 22:51:10Z, 1.228 session hours on one T4, $0, failed_step null. TS-05's contract proof now runs and passes on the committed files. The row stays `building` until a fresh verifier pass.

## Result (published as preregistered, Amendment 3)

| What | Measured | Criterion | Verdict |
| --- | --- | --- | --- |
| Bad adapter (noise from run-a, sha256 5e382fc0…) | +0.67 points against base (63.43 against 62.75), 95% paired CI 0.17 to 1.17; valid-SQL up 0.08 | prereg promotion rule | **blocked** (failed: gain) |
| run-a (N2.1, 1-GPU LoRA) | +8.02 points (70.77), CI 6.71 to 9.36; valid-SQL up 0.84 | prereg promotion rule | promoted |
| run-2gpu (N3.1, 2-GPU DDP LoRA; first eval) | +7.85 points (70.61), CI 6.51 to 9.19; valid-SQL up 0.84 | prereg promotion rule | promoted |
| run-qlora (N4.1, QLoRA) | +7.24 points (69.99), CI 5.92 to 8.55; valid-SQL up 0.56 | prereg promotion rule | promoted |
| Default (OD-4 a) | run-a, the highest execution accuracy among the promoted | Amendment 3 | run-a (serve_default.json) |
| **Gate** | bad adapter blocked, three candidates promoted | blocked and at least one promoted | **PASS** |
| Multi-LoRA, concurrency 1 | e2e p50 2,440 against 1,024 ms: **+138.4%** | at most 20% | FAIL |
| Multi-LoRA, concurrency 4 | e2e p50 4,785 against 1,109 ms: **+331.3%** | at most 20% | FAIL |
| Multi-LoRA, concurrency 16 | e2e p50 5,629 against 1,566 ms: **+259.5%** | at most 20% | FAIL |
| **Serving** (every level, no invalid level, 0 failed requests in 2,304) | | at most 20% at every level | **FAIL** |
| Drift (base-again against base) | e2e p50 +0.7%, -0.0%, -0.0% | reported, not judged | none |

- Every cell holds 192 ok requests (64 by 3 repeats), and every request decoded exactly 64 tokens (usage).
- Single LoRA (run-a alone) against base, e2e p50: +137.6% at c1, +135.2% at c4, +119.6% at c16. Reported, not judged.
- The base pass is identical, prediction by prediction, to N2.1's (0 of 3,579 differ). run-a differs from N2.1's run-a on 27 predictions (4 change correctness) and run-qlora from N4.1's on 13 (1). Same engine, settings and data; that is the run-to-run noise of the LoRA kernels. The gains match N2.1's (+8.02) and N4.1's (+7.26 against +7.24 here).

### Why multi-LoRA costs so much on this T4 (evidence, then what is not known)
1. **LoRA itself costs about as much as the whole overhead at concurrency 1; at 4 and 16, mixing adapters in a batch adds more than LoRA alone.** (Corrected 2026-12-11 after the N6.1 verifier: this heading first said the overhead was mostly LoRA itself rather than the adapter count, which holds at concurrency 1 only. One adapter alone adds +137.6% of the three adapters' +138.4% at c1, but +135.2% of +331.3% at c4 and +119.6% of +259.5% at c16, less than half; the bullets below were right and are unchanged.)
   - Per decode step, `(e2e - ttft) / 63` p50 is: base 15.6, 15.9 and 19.0 ms at c1, c4 and c16; single 37.2, 37.5 and 40.6 ms (2.39x, 2.36x and 2.14x base's at c1, c4 and c16); multi 37.3, 71.8 and 75.0 ms.
   - At c1 the requests go one at a time, one adapter each, and multi equals single (+138.4% against +137.6%).
   - At c4 and c16 a batch holds requests for three different adapters, and the step time roughly doubles again (71.8 against 37.5 ms at c4).
   - The offline eval engine shows the same 2x: base's pass 109.7 s, each adapter's 234.6 to 244.8 s (N2.1 saw 117.1 against 241.5 s).
2. **Prefill is about 2x as well.** TTFT p50, single against base: +97.6% at c1, +123.6% at c4, +139.0% at c16. Multi: +103.9%, +142.7%, +145.0%.
3. **TPOT is not a valid per-token measure for the adapters in this bench.**
   - ibench's tpot is (last text chunk - first) / (tokens - 1). For 97% of adapter requests, the last text chunk arrives about 1.5 s (multi at c4 and c16: about 2.8 s) before the stream ends. For base the gap is 1 to 3 ms.
   - With `ignore_eos` every request decodes 64 tokens, but the adapters' answers end at a median of 24 tokens (the eval passes: 24 or 25, finish_reason stop on 99.9% of rows). After that the adapters stream tokens that add no text.
   - So their TPOT p50 (13.9 to 16.0 ms for single, below base's) counts only the text part, while e2e counts all 64 decode steps.
   - Which tokens they emit is not recorded (the bench keeps no text). This is consistent with special tokens after the end of the answer, but not shown.
   - The judged metric (e2e, OD-10 a) is unaffected: every request has 64 tokens by usage.
4. **Kernels and settings, as recorded.**
   - The servers ran with `--enable-lora --max-loras 3` (single: 1) and `--max-lora-rank 16` (run.json engine_extra_args), the adapters' rank, so the rank is not padded.
   - The vLLM 0.34.0 eval engine in the same session, with the same LoRA settings and max_loras 1, logged "Using PunicaWrapperGPU", then "Using default LoRA kernel configs" (a warning: no tuned Triton LoRA kernel configs for this GPU), and captured CUDA graphs with LoRA on (102 piecewise, 70 full). So the LoRA path was the Triton Punica kernels with untuned default configs under CUDA graphs, not an eager fallback.
5. **Not known from this run.**
   - The four bench servers' own logs are in the Kaggle version's saved output (/kaggle/working/n51/engine_logs), not in the results zip. The orchestrator downloaded and read them after the landing (2026-12-11): single.log and multi.log each log "Using PunicaWrapperGPU" and "Using default LoRA kernel configs" and capture CUDA graphs with LoRA on (102 piecewise, 70 full). base.log and base-again.log capture 51 piecewise and 35 full graphs. Each server answered 648 completions with 200. So item 4 holds for the servers themselves.
   - No profiler ran, so the split of the 2.4x between the LoRA shrink/expand kernels, their default configs on sm75, and anything else is not measured.
   - Whether tuned LoRA kernel configs for the T4, or another vLLM version, would change the result is untested. That is later work and would need its own prereg.
6. **Reading.** On this T4 with vLLM 0.34.0, serving a rank-16 LoRA on all seven projections of Qwen2.5-1.5B more than doubles the time of every prefill and decode step, and mixing three adapters in a batch doubles the decode step again. The PRD's "no more than 20%" does not hold here, by a wide margin, at every level. The page publishes it as a FAIL with these numbers.

### The noise adapter
- Replacing run-a's B matrices with seeded noise of the same norm (A unchanged) made a model that answers almost like base: 493 of 3,579 predictions differ from base's, 82 change correctness, and the gain is +0.67 points.
- The rule blocked it on the gain (below 5 points), not on validity. Its CI (0.17 to 1.17) excludes zero, so on the CI part alone it would have passed. The 5-point bar is what blocked it.
- A random update of the learned update's norm barely moves this model; that is what blocking a corrupted adapter means here.

### Limits
- One session, one T4, one vLLM version (0.34.0), and one adapter rank and target set.
- Client-side latency through ibench's loadgen on the same host's 4 vCPUs.
- Fixed 64-token decoding with ignore_eos: the adapters' tail tokens carry no text (above).
- The bench server logs are outside the results zip (Kaggle saved output only); they were read after the landing (item 5).
- The bad adapter is one corruption (noise, seed 0).
- run-2gpu's first eval is in this session; nothing compares it with an earlier one.

## Kernel metadata for the push (orchestrator)
Push from `git show t2s-n51-v1:notebooks/kaggle/n51_promote_serve.ipynb` (compared byte for byte with the working copy, as for N4.1), with this kernel-metadata.json beside it:

```json
{
  "id": "biplob819/train-to-serve-n51-promote-serve",
  "title": "train-to-serve-n51-promote-serve",
  "code_file": "n51_promote_serve.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": [
    "biplob819/train-to-serve-n21-lora-1gpu",
    "biplob819/train-to-serve-n31-lora-2gpu",
    "biplob819/train-to-serve-n41-lora-vs-qlora"
  ],
  "model_sources": []
}
```

Accelerator: GPU T4 x2 (one used). Optional secret `HF_TOKEN`, as before. If Kaggle cannot mount the three outputs, the fallback (OD-5 b, D-23) is a private dataset of n21_adapters.zip, n31_adapters.zip and n41_adapters.zip made by the orchestrator, listed in `dataset_sources`; the notebook needs no change. Check `kaggle quota` covers the 5.92 h cap first.

## Plan for the one Kaggle run (recommended options; spec.md, "Run plan")
- One free Kaggle session, GPU T4 x2 with one T4 used: **about 1.1-1.7 h expected** (66-101 min), **5.92 h worst case** (the sum of the step budgets, 355 min), about 2.3 h in a realistic bad case (LoRA setups twice as slow as base and the noise adapter's pass at the 256-token cap).
- Adapters: the N2.1, N3.1 and N4.1 kernels' saved outputs attached as inputs (OD-5 a); no upload; each adapter checked against its committed sha256 by `t2s adapters-fetch` before anything uses it. Fallback (OD-5 b): a private Kaggle dataset of the three zips, made by the orchestrator.
- ibench: `v0.4.1`, installed in the vLLM venv with its own dependencies.

## History
- 2026-12-11: node started (`node_start.py N5.1 --mark-building`: GO; changed-tests baseline 3cb326d). Baseline suite before any N5.1 change: 1686 passed in 243.9 s (pytest), 4:04.6 wall (M2). ibench tags read from the local inference-bench clone: v0.4.1 is the newest; `git diff --stat v0.3.0 v0.4.1` over src/ibench/{loadgen,schema,results,gpu,mock_server,workload}.py is empty, and pyproject.toml differs only in the version.
- 2026-12-11: ibench pinned: `ibench @ git+https://github.com/biplob819/inference-bench@v0.4.1` in pyproject.toml's dependencies (hatch `allow-direct-references`; uv.lock resolves the tag to 63daa1cb). Chosen because it is the newest tag and the modules N5.1 calls are byte-identical to v0.3.0's (spec.md, Scope 2).
- 2026-12-11: M2 (D-21). Tests first: tests/test_w01_harness.py's pinned command now names `-p xdist.plugin -n 4` when pytest-xdist is in pyproject.toml; with gates.tsv and CI unchanged, 2 of 7 harness tests failed (`ts-n51/tests-first-m2.log`). Then gates.tsv, ci.yml and the Makefile's TEST moved to the new command, pytest-xdist 3.8.0 in the dev group: 7 of 7 pass. Full suite under the gate command: 1686 passed in 75.4 s and again in 81.3 s (`ts-n51/suite-xdist1.log`, `suite-xdist2.log`), against 243.9 s serial; ruff exit 0.
- 2026-12-11: tests first (CPU, no network). New: tests/n51_helpers.py, test_n51_gate.py, test_n51_serve.py, test_n51_guards.py (the safety proof), test_n51_adapters.py, test_n51_land.py, test_n51_notebook.py, test_n51_pipeline.py (the logical proof), test_n51_serve_run.py (the contract proof, skips until results/n51 lands); the minors' cases in test_n41_land.py (M-b: "peak through the step") and test_n31_scaling.py (M-e: step_tokens of different lengths). Against the code before the build: 7 test files cannot be collected (`t2s.gate`, `t2s.serve`, `t2s.adapters`, `t2s.land_n51` do not exist), 27 failed (every notebook case, the M-b and M-e cases), 195 passed (the rest of test_n31_scaling and test_n41_land). Log: `ts-n51/tests-first.log` in the session scratchpad.
- 2026-12-11: the CPU build (acc8b4b): t2s.gate, t2s.serve, t2s.adapters, t2s.land_n51, Amendment 3 in t2s.guards (`n51` in AMENDMENTS, `generate --prereg n51` checks the committed serving config), the CLI (`adapters-fetch`, `corrupt-adapter`, `gate`, `serve-bench`, `serve-report`, `land --node N5.1`), configs/serve/multilora.yaml, notebooks/kaggle/n51_promote_serve.ipynb (generated from the N4.1 notebook; the shared step runner byte for byte; TAG `t2s-n51-v1`, PREREG_SHA256 None). The minors in f10c3cb. Test corrections after the tests-first commit, each an expectation that was wrong, not a weaker check: (1) the CPU pipeline's tiny adapters record no base model name (the tiny model is built from a config) and have rank 4, so the fixture names the tiny model in the zipped adapter_config.json and sets max_lora_rank to the tiny rank; (2) the gate writes gate.json when it refuses, so a failure at gate may hold it, and the later-file case now fails at generate; (3) the gate test's engine keys are its own literal list (L-18). Engine logs are written next to the results, never inside them (they were first inside, and the partial-landing cases showed a bench's log counted as a later step's file).
- 2026-12-11: found while writing the break list: the N2.1 and N3.1 kernels saved the unpacked adapter folders next to their zips (N3.1 RUN-STATE: "6 adapter files, 3 per run"), so `adapters-fetch`'s "found twice is ambiguous" would have refused on Kaggle. Tests first (3 failed, `ts-n51/tests-first-copies.log`), then each copy is checked, zips first, and the first with the committed sha256 is kept, the others listed (e803a02).
- 2026-12-11: M2 measured again with N5.1's tests (2,037 tests): `-n 4` 158.8 s (each worker re-ran the module fixtures), `-n 4 --dist loadfile` 131.1 s and 129.3 s; the gate command moved to `--dist loadfile` (D-21 amended in the same commit).
- 2026-12-11: mutation pass. `harness/mutate_n51.py` (236 single-key breaks on the list run): the first full pass caught 211 and 25 survived, 0 errors, 0 timeouts (`ts-n51/mut51-full.log`). None was a missing guard; each was a check no test reached on its own, or a test that asserted only that some problem existed (L-18): GA-distinct, GA-check-files, GA-rule-key, GA-tie-order, S-simulated-bool, S-candidates, S-scale, S-already, S-prompts, S-r-twice, S-r-plan, S-r-run-id, S-r-run-json, S-r-sim-row, S-r-models, S-r-req-ids, S-r-count, A-follow-links, A-link-dirs, L-no-amendment, L-adapters-list, L-serving-plan, L-written-raw, L-written-serving, L-bad-simulated. Each got a test that holds the check (one targeted message per not-the-plan case). A-follow-links and A-link-dirs were one guard written twice (os.walk does not follow links, and a filter dropped linked folders), so each survived alone; the filter is removed and its break dropped (the list is now 237: also the four new copy-selection breaks, A-ambiguous gone). Rerun of the 25 survivors plus the changed adapter breaks: 30 of 30 caught (`ts-n51/mut51-rerun.log`). `--check` passes on mutate_n51 (237), mutate_n41 (283) and mutate_n31 (137). mutate_n41's four breaks whose text moved with the shared code: 4 of 4 caught (`ts-n51/mut41-rerun.log`). mutate_n31's breaks on the guard and the pair checks: 10 of 11 caught, S-steps survived because M-e's length check now meets it first; a test that keeps the lists equal and changes only a summary's steps (5571afc), and the rerun is caught (`ts-n51/mut31-rerun2.log`).
- 2026-12-11: gates on 5571afc. Full suite under the gate command: 2069 passed, 1 skipped (the contract proof, until results/n51 lands), pytest exit 0, 140.5 s with the mutation rerun running alongside (`ts-n51/suite-final.log`); `ruff check .` exit 0. `node_converge.py N5.1`: PASS, exit 0 (proofs and proofs-run skip: no green row; `ts-n51/converge2.log`). The proofs dry run with TS-05 green in memory is not done: the contract proof skips until the run lands, so proofs-run would fail by design.
- 2026-12-11: the owner's answers (2026-12-10, about 21:00Z, relayed word for word by the orchestrator) are D-23: "Accept all (Recommended)" for OD-1 to OD-10 and OD-12, "20%, at every level (Recommended)" for OD-11, "This week, after review (Recommended)" for OD-13; the expansion to options is the orchestrator's reading. docs/prereg.md gains Amendment 3 with every slot filled from them (the recommended values, the Kaggle hours slot saying this week after review, the adapters slot naming the fallback); docs/prereg-n51-draft.md is removed; configs/serve/multilora.yaml is unchanged (it held the recommended options). The notebook's `PREREG_SHA256` pins the committed prereg (915d9903…) and its "not runnable yet" note is gone. Tests: the committed amendment holds the owner's words and the parsed slots as literals and allows the serving config; a Save & Run All end to end with the committed prereg as the clone's passes setup's pin; the N5.1 helpers read the committed amendment (and cut it off where a case adds its own); the N4.1 notebook tests now use the N4.1-era prereg (the committed file with Amendment 3 cut off), whose sha256 is still the pinned 4a0f6a76… and equals `git show t2s-n41-v1:docs/prereg.md`. The CPU pipeline's serving report now applies the owner's criteria (a simulated verdict). mutate_n51's notebook break moved to the pin (N-prereg-pin): caught.
- 2026-12-11: gates after the amendment. Full suite: 2070 passed, 1 skipped (the contract proof), pytest exit 0, 141.2 s (`ts-n51/suite-d23.log`); `ruff check .` exit 0; `--check` exit 0 on mutate_n51 (237), mutate_n41 (283) and mutate_n31 (137); N-prereg-pin caught (`ts-n51/mut51-pin.log`); `node_converge.py N5.1`: PASS, exit 0 (proofs and proofs-run skip: no green row; `ts-n51/converge-d23.log`). docs/prereg.md sha256 915d990341a175a14c85e5eef82d84c3e1b83662efc8a5003d36172df021fb5b. Next: a fresh pre-run review of this commit, then the tag `t2s-n51-v1`.
- 2026-12-11: the pre-run review of d74b894 was READY, no blockers. Its minors:
  - (1) config_hash, fixed tests first (b171b0d, 3 failed before the change; `ts-n51/tests-first-hash.log`). The hash was `config_hash` over a dict holding `spec.__dict__` itself, so it took in the random port EngineServer assigns after the spec is built, and it left out concurrency. All runs of a setup would have shared one hash, while ibench's tools group runs by it (spread.py, land.py). It is now ibench v0.4.1's own convention: `ibench.results.config_hash(ibench.cli.hashed_config(run))` over run.json's hashed fields. Those cover cell, concurrency, engine args, workload, requests and the rest, but never the repeat, the port or the session. So the repeats of one setup and level share one hash, every setup and level has its own, and the hash is reproducible from run.json. The workload id now names the output-token count (`t2s-held-out@<hash>:64tok`), so max_tokens is in the hash. The report refuses a run whose config_hash is not ibench's hash of its fields. The landing fixture rewrites a mock run as a measured one and recomputes the hash, as a real run would. mutate_n51 gains two breaks (hash-check, hash-set; 239 in all).
  - (2) stale docs fixed: docs/kaggle.md and spec.md no longer say "not runnable yet" or PREREG_SHA256 None; spec.md no longer names measured_after_failure (every N5.1 step goes through measured()); guards.py's refusal and docstring no longer name the deleted draft.
  - (3) noted as a known limit, not changed. A gate refusal or a generate failure skips every bench, because each step after a failure is skipped and the run lands partial. A bench that ibench stops at its deadline exits 1, so the later benches are skipped too. An incomplete base-again (missing runs) makes serving.json "not comparable" with the reason, so there is no verdict even if base, single and multi finished. The trade is deliberate (D-22): a partial or not-comparable run is published as such rather than judged on part of the plan. The cost is that a late failure can leave the judged comparison (base against multi) without a verdict.
- 2026-12-11: gates after the review minors. Full suite: 2073 passed, 1 skipped (the contract proof), pytest exit 0, 141.8 s (`ts-n51/suite-m1.log`); `ruff check .` exit 0; `--check` exit 0 on mutate_n51 (239), mutate_n41 (283) and mutate_n31 (137); `node_converge.py N5.1`: PASS, exit 0 (`ts-n51/converge-m1.log`). Breaks: S-hash-check caught. S-hash-set first hashed `{**run, "port", "repeat"}` and survived, because ibench's hashed_config ignores keys outside its field list (the property the fix relies on), so the break was equivalent. It now drops concurrency from the hash, and that is caught (`ts-n51/mut51-hash.log`, `mut51-hash2.log`). The notebook and docs/prereg.md did not change: PREREG_SHA256 is still 915d9903…, the prereg's sha256.
- 2026-12-11: the measured run. Kernel biplob819/train-to-serve-n51-promote-serve version 1, tag `t2s-n51-v1` (a839e74), pushed 2026-12-10T21:37:01Z, finished 22:51:10Z, session_hours 1.228, $0, failed_step null. Steps (min): setup 2.26, vllm-smoke 3.57, prep 0.81, adapters 0.25, corrupt 0.17, generate 20.11, gate 0.76, bench-base 6.9, bench-single 14.95, bench-multi 17.5, bench-base-again 6.16, serve-report 0.12. That is inside the 1.1-1.7 h expected; no step neared its budget. The adapters mounted through kernel_sources at /kaggle/input/notebooks/biplob819/<kernel>/. adapters-fetch found each one twice (zip and unpacked folder, as the fix of e803a02 expected) and took the zip. The saved output holds n51_results.zip, the fetched and bad adapters, smoke.json and the four engine logs (by design: OD-3 a, L-20). The zip (sha256 89c689ae…, 140 entries) and the kernel log were downloaded by the orchestrator and read as untrusted data (python3 -I).
  - The first `t2s land --node N5.1` was REFUSED on one problem. adapters-fetch writes its report with sorted keys (run-2gpu, run-a, run-qlora), and the landing compared the labels in the config's order. The test fixture had written them in the config's order, so no test saw it (L-23). Tests first (the fixture now writes the file as the CLI does: 3 landing tests failed), then the landing compares the labels as sets. mutate_n51's L-adapters-list break was rewritten and is caught. The second landing: PASS, full run, every check passing. Its compute-log row listed the levels as text (c1, c16, c4); a test and a fix order them by number.
- 2026-12-11: gates after the landing. Full suite: 2076 passed, 0 skipped (the contract proof runs now, and a test reproduces the overhead analysis above from the committed files, L-12/L-14), pytest exit 0, 140.0 s (`ts-n51/suite-landed.log`); `ruff check .` exit 0; `--check` exit 0 on mutate_n51 (239), mutate_n41 (283) and mutate_n31 (137); `node_converge.py N5.1`: PASS, exit 0 (proofs and proofs-run skip: no green row; `ts-n51/converge-landed.log`). A dry run of the proofs and proofs-run gates with TS-05 green in memory only (catalog not edited; `ts-n51/dry.py`): proofs PASS (every dimension proven), proofs-run PASS (3 proof tests ran and passed, each checked by name), exit 0 (`ts-n51/dry-landed.log`). TS-05 stays `building`; a fresh verifier flips it.
- 2026-12-11: fresh verifier: PASS, no blockers.
  - It recomputed independently:
    - the landing is byte-identical to the zip, the prereg sha is pinned, and no weights are committed;
    - the gate from per-row predictions with its own bootstrap: bad +0.6706 blocked; run-a +8.019, run-2gpu +7.851 and run-qlora +7.237 promoted; default run-a;
    - serving from the 36 raw runs: multi +138.4% / +331.3% / +259.5%, FAIL at every level; 0 of 2,304 requests failed;
    - the per-step decode and TTFT figures, the bench engine logs (Punica, default LoRA kernel configs, CUDA graphs), and the TPOT caveat.
  - Proofs and proofs-run with TS-05 green in memory: PASS, 3 proof tests by name.
  - Its minors are fixed in the records: the per-level step ratios, the bench logs now read, and the changelog's batch ratio and stale lines.
  - TS-05 is flipped to green: the node is complete. Its gate verdict is PASS and its serving verdict FAIL, both published.

