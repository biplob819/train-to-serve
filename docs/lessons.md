# Lessons

<!-- One entry per mistake that reached review. Say what happened, why, and the control that now prevents it (a gate, a test, a principle). A lesson without a control is a wish. -->

## L-1: (example) A test passed because it was skipped

**What happened:** A row flipped green while its proof test carried a skip marker.
**Why:** Nothing checked that a cited test actually runs.
**Control:** `node_converge.py` gate `proofs` fails any skipped test it is pointed at.

## L-2: A guard test passed because its condition was never true (carried over from inference-bench W0.1)

**What happened:** In W0.1 the only prereg check asserted only when `results/raw/` had files, so putting `[X]` back into prereg still passed every test. The test cited as its safety proof checked the helpers, not the guard. Two more tests (hook installed, CI triggers) passed on a hidden `return` in CI and on substring matches that a commented-out line still satisfied. The verifier caught all four by breaking the guarded thing and re-running.
**Why:** The tests were written to pass, not run against a broken input to see them fail.
**Control:** Every proof test is checked against a deliberate break before its row flips green: break the guarded thing, confirm the test fails, restore. Conditional guards get an unconditional twin (`test_prereg_has_no_placeholders_now`), and environment exits use `pytest.skip` so they show as skipped, never as passed.

## L-4: The hook test accepted a hook that could never run, and the proof gate missed runtime skips

**What happened:** The gpu-cluster-scheduler W0.1 verifier found two gaps.
- The pre-push hook test passed for a hook whose command was commented out (`exit 0` after it), and for a hook that was not executable, which git never runs.
- The `proofs` gate only read decorators, so a cited proof that called `pytest.skip()` at runtime still counted as "proven".
- Smaller gaps: `[XX]`, `[n]` and `___` slipped past the prereg check; `shell:` overrides and `PYTEST_ADDOPTS` in CI could stop pytest from really running; and the PRDs still showed `[X]` where the prereg had values.
**Why:** The tests checked that the right words were present, not that the thing would work.
**Control:**
- The hook test requires an executable hook whose last live line is the `exec python3 ... node_converge.py --pre-push` command.
- A new closing gate, `proofs-run`, runs every cited proof test with `-rs` and fails on any runtime skip.
- The prereg pattern is widened, and CI lines are checked for `shell:` and `PYTEST_ADDOPTS`.
- The PRDs quote the prereg values.

## L-5: Checks that look at text can be fooled by text; check behaviour and exact values

**What happened:** The train-to-serve and voice-rag-reference W0.1 verifiers fooled the L-4 checks:
- A hook with `exec true` or `[ 1 ] && exit 0` before the real line, a `#!/usr/bin/false` shebang, a wrong script path, or `core.hooksPath=/dev/null`.
- `addopts = "--collect-only"` in pyproject, which made every gate "pass" with LICENSE deleted.
- An empty prereg, or one with a threshold line deleted.
- Data-card licences of `TBD`, `-` or `http`.
- A truncated LICENSE.
- Writes to `GITHUB_ENV` in CI.
- A missing record of the NVIDIA service terms (voice-rag).
**Why:** The tests matched patterns in files instead of running the thing or comparing it with the exact value it must have.
**Control:**
- The hook test runs the real hook with a stand-in `python3` and asserts the exact call and the exit code passed through.
- `proofs-run` overrides `addopts` and requires a passed count of at least the number of cited tests, with no failures.
- The owner's threshold strings must appear verbatim in prereg, and the PRD must quote them.
- LICENSE is pinned by sha256.
- Data-card rows need `https://`, a recognised licence and "No" weights redistributed.
- CI bans `GITHUB_ENV`, `GITHUB_PATH`, `defaults:` and pytest `addopts`.
- The data-card and threshold tests are cited as proofs.

## L-6: Counting passes is not checking proofs; config files can empty a test run

**What happened:** In the second verifier round:
- A `tests/conftest.py` that deselected the cited proofs still passed `proofs-run`, because parametrized tests made up the count.
- A `pytest.ini` with `addopts = --co` turned the plain test gate into a no-op.
- The voice-rag service-terms check looked at the first matching line only, so whole bullets, or their links, could go.
- The licence allowlist matched substrings.
- The promotion rule wording was not pinned.
**Control:**
- `proofs-run` writes a JUnit report and checks every cited test by name: each must have run, and every parametrized case must have passed.
- The test command everywhere is `uv run pytest -q -c pyproject.toml -o addopts=`, so no other config file or addopts applies.
- Pyproject pytest options are allowlisted.
- CI steps must equal an exact list.
- Service terms are checked per bullet, with the official link.
- Licence cells must match exactly.
- The promotion rule strings are pinned.

## L-7: Code inside the test run can lie about the results; pin it

**What happened:** In the third train-to-serve round, a 7-line, ruff-clean `tests/conftest.py` with a `pytest_runtest_makereport` hookwrapper forced every outcome to "passed". Both the test gate and `proofs-run` passed with LICENSE deleted. A `runs-on:` pointing at a runner that does not exist would also have meant CI never ran.
**Control:**
- A new structural gate, `conftest`, requires every conftest.py to be pinned by sha256 in `harness/conftest.sha256`, so a new or changed conftest fails converge until its pin changes in review.
- The CI test pins `runs-on: ubuntu-latest`.
- Licence cells allow only a link, "HF metadata" or the Llama notice inside parentheses, and need at least one real licence.

## L-8: Installed pytest plugins load themselves; turn autoload off

**What happened:** In the fourth train-to-serve round, the same outcome-forcing hook, registered as a `pytest11` entry point, passed every gate.
**Control:**
- Every test command (gates.tsv, CI, and so proofs-run) runs with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` and names any needed plugin with `-p` (inference-bench: `-p pytest_asyncio.plugin`).
- The `conftest` gate and the harness test fail on any `pytest11` in pyproject.toml.
- The bar for the gates is honest mistakes and cheap shortcuts. Code written to forge results is for diff review, which every push gets from the owner.

## L-9: Review the run before spending the GPU hours

**What happened:** A fresh pre-run review of N2.1, done before any Kaggle time was spent, found two problems:
- The CUDA 12 fallback (`vllm==0.32.0` from PyPI) would have pulled a CUDA 13 torch and failed to start.
- vLLM turns prefix caching on by default, so repeats of the same prompts would have hit the cache while every run recorded `prefix_cache=false`.

It also found:
- NaN GPU readings that broke the build
- an engine that could be orphaned when start was interrupted
- NaN in spread.json
**Why:** Mocks cannot show an engine's defaults or a wheel index's CUDA build. Those only show on the real stack.
**Control:**
- Every GPU node gets a pre-run review before the owner spends GPU hours.
- Engine features the run records (prefix cache, quantisation) are set explicitly in both directions, never left to the engine's defaults.

## L-10: A mutation check can run stale bytecode

**What happened:** In the N1.1 re-check, the builder's mutation run swapped `return "INTEGER"` for `return "NUMERIC"`. The swap keeps the file the same size, and the restore landed in the same second. Python checks only a source file's mtime and size before reusing `__pycache__`, so later runs kept executing the mutated code. That can make a mutation look missed, or make the restored code look broken.
**Why:** Mutation runs edit and restore source files faster than the mtime resolution.
**Control:** Mutation runs set `PYTHONDONTWRITEBYTECODE=1` and delete `__pycache__` under src/ and tests/ before each run and after each restore. Same-length swaps are no longer trusted without that.

## L-11: A mutation that broke a guard turned a test into a 3 GB download and a hang

**What happened:** In the N2.1 mutation run, the mutation that removed the guard call from `t2s train` let the safety test's CLI call on the real config go on to load Qwen2.5-1.5B from the Hub. The model weights (3.1 GB) were downloaded, which the brief forbade, and the suite hung. The mutation script and its log sat in the shared scratchpad root. Another node's builder ran it by mistake, so two copies edited the same files at once. Killing the hung run left one mutation (the missing guard call in `cmd_train`) applied in the tree. The weights were deleted, the guard call restored, and every mutation's text checked absent before the commit.
**Why:** A test reached a code path that can use the network, and was safe only while the code under test was correct. The mutation runner had no timeout that killed the whole process tree, no lock, no restore on SIGTERM, and lived where other builders could run it.
**Control:**
- Tests that call a guarded entry point stub out model and tokenizer loading (`tests/test_n21_guards.py`), so a broken guard fails in seconds with no network. Mutation runs also set `HF_HUB_OFFLINE=1`.
- Mutation tools live in a per-node scratch subfolder (`scratchpad/ts-n21/`), never the scratchpad root. They take a lock file (`tmp/mutation.lock`), restore the file on SIGTERM, and kill the whole process group at a 300 s timeout.
- Before every commit after a mutation run, check that each mutation's original text is present and its mutated text absent.

## L-12: A decision promised an output that was never published (carried over from gpu-cluster-scheduler L-13)

**What happened:** In gpu-cluster-scheduler, a decision and the N3.1 spec said a down-time split was published. It was not in any run summary, set summary, verdict file or README line until the N3.1 verifier found the gap.
**Why:** The promise was written while the model was designed. Tests checked the outputs that the code produced, not the claims made in the prose, so nothing linked the two.
**Control:**
- Every "is published", "shows" or "is reported" claim in a decision or spec gets a test that finds it in the outputs: the field in the committed results and, where the claim says so, the line in the README.
- When such a claim is reworded, the test changes in the same commit.
- Applied here: the claims in the N2.1 spec and D-9 are listed in `specs/N2.1-lora-1gpu-baseline/RUN-STATE.md` (audit of 2026-12-07) with the test or gap behind each one.

## L-13: A mutation count was claimed for a guard that had an untested key (carried over from gpu-cluster-scheduler L-14)

**What happened:** gpu-cluster-scheduler's N3.1 RUN-STATE said "64 of 64 mutations caught". Dropping only `inqueue` from a four-key refusal set (`running`, `pending`, `inqueue`, `unknown`) survived the full suite. The listed mutation had dropped three keys at once, and the `running` case caught it.
**Why:** The mutations were written per guard, not per key. A mutation that removes several keys is caught by any one of them, so it hides the keys that have no test.
**Control:**
- A mutation count is claimed only after a single-key mutation for every key in every refusal set (every tuple or set a guard loops over), and the count can be reproduced by re-running the listed mutations.
- Parametrised refusal tests list one case per key.

## L-14: A reviewer's numbers went into the repo without being reproduced (carried over from gpu-cluster-scheduler L-15)

**What happened:** In gpu-cluster-scheduler, the first N3.1 review said the strict bind rule changes no committed number. It moves one job. The same review's placement counts could not be reproduced and were quoted in the README. The re-review's explanation of the long admission waits did not hold either.
**Why:** Numbers from a reviewer were treated as checked because a reviewer wrote them.
**Control:**
- A reviewer's number, count or explanation goes into the repo only after the builder reproduces it from the committed results with a test.
- A number that cannot be reproduced is left out, and the report says so.

## L-15: A per-example metric was cut off for examples that ran more than once (carried over from gpu-cluster-scheduler L-16)

**What happened:** In gpu-cluster-scheduler, a per-job metric defined for one attempt per pod stopped counting at the first full placement once re-run jobs existed, and a test pinned the gap as intended. The median moved from 0.35 to 0.81 GPU-h when it was corrected.
**Why:** The formula assumed one attempt. The extension kept its cut-off and wrote a test that pinned the gap.
**Control:**
- Every per-example (here: per-row, per-run) metric states, in the spec, what it does when the example timed out, errored or was retried.
- A test with such a case checks each per-example metric.

## L-16: The failure paths of a GPU run were thinner than its happy path (N2.1 pre-run review 2)

**What happened:** A second independent pre-run review of tag t2s-n21-v1 found no certain break but seven major issues, all on the paths a run takes when something goes wrong or runs slow:
- Budgets were set from the expected times: the training step's kill was 10 minutes over its in-run guard, though model load, tokenising and saves come on top, and padding makes the compute tokens 1.68x the real ones.
- A setup or smoke failure left no session.json and no zip, and `t2s generate` wrote nothing until all four passes had finished.
- The smoke report was promised as evidence but never published.
- A committed failed run would have made the contract test skip, as if no run had happened.
- Validity could depend on CPU speed through wall-clock time left over from an earlier statement.
- A mutation count was written without a log behind it, and a builder report said a key was covered when no test had it (`edit` in the denied functions).
**Why:** Tests and estimates were written for the run that works. Each failure path was reasoned about, not exercised, and claims about tests were not checked against a log.
**Control:**
- Every notebook step, setup and the smoke included, goes through one wrapper, and tests run the notebook's own helpers on a setup and a smoke failure: session.json and the zip must exist and nothing may raise (tests/test_n21_review2.py).
- Each step budget is tested against the in-run guard with a margin (50 min for training).
- Partial outputs are written as they finish, and a test kills a later pass.
- The contract test fails, rather than skips, on a committed failed or partial run.
- A mutation count or "covered by" claim in RUN-STATE cites the log or the test that shows it, and keys are mutated one at a time with the "exactly these" pins deselected, so a behavioural test must catch each one.

## L-17: The CPU suite's library versions hid a failure in the GPU environment's (N2.1 Kaggle attempt 1)

**What happened:** The measured Kaggle run passed setup, the vLLM smoke and prep, then failed at train-run-a in 0.26 min: Kaggle's preinstalled torchao 0.10.0 made peft 0.21.2's `get_peft_model` raise ("Found an incompatible version of torchao") for every nn.Linear it wraps. Three pre-run reviews and the CPU suite passed, because the suite runs peft 0.22, which only warns, and has no torchao.
**Why:** Setup checked imports and versions of the kernel's stack, not the call the run makes with it. The training path was first exercised in the target environment by the measured step itself, after the smoke.
**Control:**
- Setup runs the run's own library path, with the run's config, on a tiny CPU model in each environment the run uses (`t2s peft-check` in the kernel and in the vLLM venv), so a broken library or optional dependency fails setup in its first minutes, recorded as `failed_step: setup` (tests/test_n21_attempt1.py).
- An optional dependency the run does not use and the target image ships is removed in setup and its absence asserted, rather than left to whatever version the image has.
- A pre-run review lists the versions the target environment has (from the last session's freeze when there is one) next to the suite's, and names the calls whose behaviour differs between them.

## L-18: A test parametrized over a guard's own key list cannot catch a key dropped from it (N3.1 break pass)

**What happened:** The first single-key break pass of N3.1's new guards (harness/mutate_n31.py, 2026-12-09) caught 75 of 123 breaks; 48 survived, with the whole suite green. None was a missing guard. Each was a test that could not fail:
- tests parametrized over `land_n31.SESSION_KEYS` or a fixture edit that lists every kernel package in one message: dropping a key from the tuple dropped its own test case;
- tampered values that a second check also refused (a step-token sum and the rank sums, a summary's world size and scaling.json's recomputation), asserted only as "some problem mentions the word";
- refusals no test reached: the `--prereg` flag sat behind the data-hash check, and the FSDP unknown-key check, rank 0 owning the registry, the epoch check on two ranks and the wrapper check inside `train` had no test.
**Why:** The tests were written from the code's own lists and asserted the topic of a problem, not which check raised it.
**Control:**
- A test of a required-key list holds its own literal list (tests/test_n31_land.py `SESSION_REQUIRED`), so shrinking the code's tuple fails a test.
- A tamper test asserts the message of the check it targets (a prefix such as `train_summary run-2gpu steps`), and where two checks overlap, a case is built that only one of them sees (tokens moved between steps keep every sum; configs that differ outside the distribution keys while each summary matches its own config).
- Every new guard is in the break script before the node converges, and the counts quoted in RUN-STATE come from its final full pass with the log path.
