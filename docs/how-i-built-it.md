# How I built it

This is how Train to Serve was built, from the repo's own records: the [changelog](../changelog.md), the
[decisions](decisions.md), the [lessons](lessons.md), the node specs and run logs under [specs/](../specs/) and the
[compute log](compute-log.md). Every GPU step ran on Kaggle's free T4 GPUs; the data is a synthetic text-to-SQL
dataset; nothing here is production scale.

## The plan: seven nodes, in dependency order

The work was split into nodes with [Build Harness](https://github.com/biplob819/build-harness). The
[build graph](graph/graph.md) mirrors the milestones of the Tech Spec, and a node could start only when the nodes it
depends on were finished and checked.

| Node | What it built | Depends on |
| --- | --- | --- |
| W0.1 | The repository, CI, the harness's own gates, the PRD, the Tech Spec and the pre-registration | nothing |
| N1.1 | The CPU smoke pipeline: prepare the data, train a tiny model for two steps, score it, record it in the run registry | W0.1 |
| N2.1 | The LoRA baseline on one T4, the held-out evaluation in vLLM, the promotion rule and a seeded rerun | N1.1 |
| N3.1 | The same training on two T4s with PyTorch DDP, and the scaling report | N2.1 |
| N4.1 | QLoRA against LoRA on memory, speed and quality, and a full fine-tune memory probe | N2.1 |
| N5.1 | The promotion gate with a deliberately corrupted adapter, and the multi-LoRA serving benchmark | N3.1, N4.1 |
| N6.1 | The dashboard, the diagrams, the README, the walkthrough and this page | N5.1 |

## The same steps for every node

1. **Spec and criteria first.** Each node has a spec, acceptance criteria, a task list and a running log of what
   happened. A start check refused to begin a node whose dependencies were not finished.
2. **Tests first.** A failing test was written before the code it covers. A capability was marked done only when
   each of its proofs cited a real test that ran and passed, never a skipped one. The gates at the end of a node ran
   the linter, the full test suite and the cited proofs themselves.
3. **Thresholds before measurements.** The owner set the thresholds before any measured run: an adapter must beat the
   base by at least 5 points, a seeded rerun must land within 1 point, two GPUs must reach 70% of ideal scaling, and
   multi-LoRA serving may add at most 20% to median latency. Each GPU node then added an amendment with its own
   choices (which runs, which settings, which levels), also before its run. Every measured command refuses to run
   while the pre-registration it needs is unfilled. Every result is published as it came out; the serving threshold
   failed and says so.
4. **Every number from a file.** Each GPU run's results come back as a zip, checked against the tagged commit it ran
   from before anything is committed. Reports such as the scaling, method, gate and serving summaries are recomputed
   from the raw files during that check. The README, the dashboard and the project page quote only numbers in
   committed files, and tests look each one up.
5. **Independent checks.** Before any GPU time was spent, someone other than the author checked each run end to end
   on paper and against the real software stack. After a run was landed, a fresh check tried to refute every claim:
   it re-derived the numbers from the raw files, changed code to see whether a test noticed, and read the logs. A
   node was finished only after it passed.
6. **Decisions and lessons are written down.** Every design call went into the decisions log before it was relied
   on. Every mistake that reached a check became a lesson, and where a machine could check it, a new test or gate.

## Node by node

**The harness (W0.1).** The first lessons were about the gates themselves. Early tests checked that the right words
were present rather than that the thing worked: a hook that could never run passed, and so did a test run that a
configuration file quietly emptied. The gates now run the real hook, check each cited test by name, pin the test
command and its configuration, and turn off pytest's plugin autoloading.

**The CPU pipeline (N1.1).** Prepare, train two steps on a tiny model, score and record, all on a laptop CPU. The
held-out filter was settled here with the owner: rows whose gold query fails, returns nothing or changes nothing are
dropped, which left 3,579 rows.

**The baseline (N2.1).** LoRA on Qwen2.5-1.5B-Instruct on one T4 in fp16, with a memory probe and a time budget
guard. The first Kaggle run stopped before training on a library version the CPU tests could not see; setup now runs
the training path's own library calls on a tiny model first. The second run passed: +8.02 points over the base
(62.75 to 70.77), and the seeded rerun landed 0.08 points away.

**Two GPUs (N3.1).** The owner chose plain DDP over FSDP, because the model with LoRA already fits on one T4. Both
runs did the same work step for step, which the scaling report checks before it computes anything. A check before
the run found that stopping an overrunning step would not have stopped torchrun's workers, which run in their own
process groups; the step runner now tracks and stops every process it starts. The result: 0.849 of ideal scaling.

**QLoRA (N4.1).** The same training with a four-bit base, and a probe of whether a full fine-tune of the 0.5B model
fits a T4 at all. QLoRA came within 0.70 points of LoRA, but saved only 618 MiB of peak memory and trained at 0.814
of LoRA's speed. The full fine-tune fits, with a peak of 9,648 MiB through one optimizer step.

**Promotion and serving (N5.1).** The gate refuses to decide on inputs it cannot vouch for (passes from different
engines, an adapter whose hash is not the one trained), then applies the rule. It blocked the corrupted adapter at
+0.67 points and promoted the three real ones. Serving three adapters added +138.4% to +331.3% to median latency,
far over the 20% allowed, and is published as a failure with an analysis of where the time goes.

**Dashboard and docs (N6.1).** A static dashboard built only from committed results, in which a test resolves every
number back to its file; the diagrams, generated from code so they can be checked; the README, the case study, the
walkthrough and this page.

## The Kaggle runs

Every GPU step ran on Kaggle's free tier, so the cost was $0. Five runs are logged: the one that stopped before
training (0.17 hours), then the baseline (2.46 hours), two GPUs (1.685), QLoRA (2.844) and the gate and serving run
(1.228). Each run was a notebook pinned to a tagged commit and to the pre-registration's hash, with a time budget for
every step and a results zip written even when a step failed. The adapters stayed outside the repo: only their
hashes are committed, and the serving run fetched them from the earlier runs' saved outputs and checked each hash
before using it.

## What the process caught

- A failure reported as a failure: multi-LoRA serving missed its threshold by a wide margin and is listed first.
- Problems found before GPU time was spent: a vLLM default (prefix caching) that would have made the results
  disagree with their own records, a kill that would not have stopped a hung two-GPU run, and a clone of the repo
  inside the folder Kaggle saves.
- Problems found after a run, fixed in the open: a landing check that compared names in the wrong order, and a
  memory figure whose name promised more than it measured.
