# Case study: Train to Serve

Every number here comes from a committed results file or from the
[compute log](https://github.com/biplob819/train-to-serve/blob/main/docs/compute-log.md). The model is
Qwen2.5-1.5B-Instruct, the data is a synthetic text-to-SQL dataset (gretelai/synthetic_text_to_sql), and every GPU
step ran on Kaggle's free T4 GPUs. Small-scale by design: a single machine, one or two small GPUs and a fixed
benchmark load.

What the results show someone deciding how to train and serve adapters, on this text-to-SQL task with a 1.5B model on free T4 GPUs: a LoRA adapter trained on one GPU gained +8.02 points of execution accuracy over the base, and a seeded rerun landed 0.08 points away; a second GPU with DDP ran at 0.849 of ideal scaling and reached the target loss in 1,324 s instead of 2,261 s; QLoRA scored 0.70 points below LoRA, saved only 618 MiB of peak memory and trained at 0.814 of its speed; the gate blocked a noise-corrupted adapter at +0.67 points; and serving three adapters from one vLLM server added 138.4% to 331.3% to median latency, far over the pre-registered 20%, most of it from LoRA itself (one adapter alone added 119.6% to 137.6%).

## What I built

A pipeline that goes from an open dataset to a served, gated adapter, with a measurement at each step. The data
step filters the test split to the 3,579 rows whose gold SQL runs in SQLite and hashes the result. A LoRA run trains
an adapter on one T4 for 1,000 steps and writes every step's loss, throughput and memory to a run registry. The same
training runs on two T4s with PyTorch DDP, with the same global batch of 16 and the same steps, and again with
QLoRA on a four-bit base. Every adapter and the base model are scored in one vLLM engine by running their SQL in
SQLite. A promotion rule, committed before any run, decides which adapters may become the default; it was tested
with a deliberately corrupted adapter. Last, one vLLM server serves the base model with three adapters at once, and
the inference-bench load generator measures the latency against the base model alone at concurrency 1, 4 and 16.

Each GPU step ran from a Kaggle notebook pinned to a tagged commit and to the pre-registration's hash, and its
results were checked against that commit before they were committed. A static
[dashboard](https://biplob819.github.io/train-to-serve/) shows all of it, built only from committed results, with a
test that traces each number to its file.

## Decisions and trade-offs

- **A synthetic dataset with a clean held-out split** rather than a well-known benchmark that may be in the model's
  training data. The cost: the gain may be larger than on a standard benchmark, and the page says the data is
  synthetic.
- **Execution accuracy, not string match.** A query is right when its result, or the database's end state for a
  change, matches the gold query's. Rows whose gold query returns nothing, or changes nothing, were dropped before
  any run, so a model cannot score by returning nothing.
- **Plain DDP for two GPUs, not FSDP or ZeRO.** The 1.5B model with LoRA fits on one T4, so sharding would mostly
  measure its own overhead; DDP measures the best two T4s can do.
- **A promotion rule with a bar, an interval and a guard**: at least 5 points of gain, a 95% paired bootstrap
  interval above zero, and valid SQL no more than 2 points lower. The corrupted adapter showed why the bar matters:
  its interval (0.17 to 1.17) was above zero, and only the 5-point bar blocked it.
- **The serving threshold applies at every level**, judged on median end-to-end latency pooled over three repeats.
  A level with a failed request would have been invalid, not a pass; none failed.
- **Nothing measured on a GPU is trusted until it is checked.** Every results zip is treated as untrusted input:
  paths, sizes and hashes are checked, numbers are recomputed from the raw files, and no model weights are kept.

## What failed

- **Multi-LoRA serving failed its threshold at every level.** Three adapters on one vLLM server added +138.4% to the
  median end-to-end latency at concurrency 1, +331.3% at 4 and +259.5% at 16, against at most 20%. Most of the cost
  is LoRA itself: one adapter alone added +137.6%, +135.2% and +119.6%. At concurrency 1 three adapters cost the same
  as one; with several adapters in a batch the cost grows again. The servers used vLLM's Punica LoRA kernels with
  their default settings for this GPU. Whether tuned kernels or another vLLM version would change the result is
  untested.
- **QLoRA saved little memory on this model.** Its peak allocated memory was 0.942 of LoRA's, 618 MiB less, and its
  peak reserved memory was higher (1.048 of LoRA's), while it trained at 0.814 of LoRA's speed. Its quality passed:
  0.70 points below LoRA, within the 2-point bound.
- **Two GPUs did not reach 2x.** Scaling efficiency was 0.849: it passed the 0.70 threshold, but a timed estimate of
  the gradient synchronisation put the upper bound at 0.990, and the rest of the gap is not broken down.
- **The first GPU run stopped before training.** Kaggle's preinstalled torchao was too old for the pinned peft, which
  the CPU tests could not show because they ran a newer peft that only warned. The run cost 0.17 hours and was
  logged, not used; setup now exercises the training path's own library calls on a tiny model before anything else.
- **The serving results were refused when first checked in**: the tool that fetched the adapters wrote their names
  sorted, and the check compared them in config order. Its test data had been written by hand rather than by the
  tool; it is now written by the tool, and names are compared as sets.

## Cost and how to reproduce

$0. Five runs on Kaggle's free tier: the one that stopped early (0.17 hours) and four measured ones of 2.46, 1.685,
2.844 and 1.228 hours. No paid GPU time was used.

Everything except the GPU steps runs on a laptop CPU with no network after installing the dependencies: the CPU
pipeline repeats every GPU step on a tiny model, the full test suite checks it, and the dashboard and diagrams are
rebuilt from the committed results. The
[README](https://github.com/biplob819/train-to-serve/blob/main/README.md) lists the commands, and the
[Kaggle guide](https://github.com/biplob819/train-to-serve/blob/main/docs/kaggle.md) has the GPU steps, each a
notebook pinned to a tagged commit.
