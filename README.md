# Train to Serve

Fine-tune a small open model with LoRA and QLoRA on one or two GPUs, measure how well training scales, gate each
adapter with a pre-registered promotion rule, and serve several adapters from one vLLM server, with numbers at every
step.

The model is `Qwen/Qwen2.5-1.5B-Instruct`, the task is text-to-SQL on `gretelai/synthetic_text_to_sql` (a synthetic
dataset, Apache-2.0), and the held-out metric is execution accuracy: the share of predicted queries whose result, or
end state for a change, matches the gold query's in SQLite. Every GPU step ran on Kaggle's free T4 GPUs.
Small-scale by design: a single machine, one or two small GPUs, a fixed benchmark load; nothing here describes a
production deployment. Nothing in the measured results is simulated.

Built node by node with [Build Harness](https://github.com/biplob819/build-harness); the build graph is in
[docs/graph/graph.md](docs/graph/graph.md). Every number below is in a committed file under `results/` or in the
[compute log](docs/compute-log.md), and a test looks each one up.

## Results at a glance

The thresholds were committed in the [pre-registration](docs/prereg.md) before any measured run. Five pass; one
fails, and it comes first.

| Threshold (pre-registered) | Measured | Verdict | Source |
| --- | --- | --- | --- |
| Multi-LoRA serving adds at most 20% to `p50` end-to-end latency against the base model alone, at every level | +138.4% at concurrency 1, +331.3% at 4, +259.5% at 16 | **fail** | `results/n51/serving.json` |
| The tuned adapter beats the base by at least 5 points, 95% paired interval above zero | +8.02 points (62.75 to 70.77), interval 6.71 to 9.36 | **pass** | `results/n21/promotion.json` |
| A seeded rerun lands within 1 point | 0.08 points apart (70.77 and 70.69) | **pass** | `results/n21/repeatability.json` |
| Two-GPU scaling efficiency at least 0.70 of ideal | 0.849 in the steady state (0.851 over the whole run) | **pass** | `results/n31/scaling.json` |
| QLoRA at most 2 points below LoRA (interval lower bound), and QLoRA promoted against base | -0.70 points, interval -1.40 to 0.00; QLoRA +7.26 over base | **pass** | `results/n41/methods.json` |
| The promotion gate blocks a deliberately corrupted adapter and promotes a real one | corrupted adapter +0.67 points, blocked; `run-a` +8.02, `run-2gpu` +7.85, `run-qlora` +7.24 promoted; default `run-a` | **pass** | `results/n51/gate.json` |

The runs behind these numbers: `run-a` `20261209T074609-54498612` and `run-b` `20261209T084811-9d5ee869`
(one GPU), `run-1gpu` `20261210T041612-2ebf1fba` and `run-2gpu` `20261210T033926-0ea91e41` (scaling),
`run-lora` `20261210T164948-f0f568ac` and `run-qlora` `20261210T152749-79ee4740` (methods); the serving runs are
`n51-<setup>-c<level>-r<repeat>` under `results/n51/raw/`.

Reported, not judged: QLoRA's peak allocated memory was 0.942 of LoRA's (618 MiB less) at 0.814 of its training
speed; a full fine-tune of `Qwen2.5-0.5B-Instruct` fits one T4 (peak 9,648 MiB of 14,912 MiB through one AdamW step).

## What the results show

What the results show someone deciding how to train and serve adapters, on this text-to-SQL task with a 1.5B model on free T4 GPUs: a LoRA adapter trained on one GPU gained +8.02 points of execution accuracy over the base, and a seeded rerun landed 0.08 points away; a second GPU with DDP ran at 0.849 of ideal scaling and reached the target loss in 1,324 s instead of 2,261 s; QLoRA scored 0.70 points below LoRA, saved only 618 MiB of peak allocated memory and trained at 0.814 of its speed; the gate blocked a noise-corrupted adapter at +0.67 points; and serving three adapters from one vLLM server added 138.4% to 331.3% to median latency, far over the pre-registered 20%: one adapter alone added 119.6% to 137.6%, and mixing three adapters in a batch roughly doubled the decode step again at concurrency 4 and 16.

Why serving costs so much here: on this T4 with vLLM `0.34.0`, one rank-16 adapter roughly doubled the time to the
first token (+97.6% at concurrency 1) and the decode step. At concurrency 1 that is about the whole three-adapter
overhead; at concurrency 4 and 16, where a batch holds requests for different adapters, one adapter alone is less
than half of it, and the decode step roughly doubled again. The
servers ran vLLM's Punica LoRA kernels with their default settings for this GPU; tuned kernels and other vLLM
versions were not tried. The run's notes are in
[specs/N5.1-promotion-multilora/RUN-STATE.md](specs/N5.1-promotion-multilora/RUN-STATE.md).

## The dashboard

https://biplob819.github.io/train-to-serve/ goes live when GitHub Pages is enabled for this repo (the deploy
workflow, `.github/workflows/pages.yml`, is committed; turning Pages on is a repository setting). Until then, open
`site/index.html` from a clone.

It has every threshold as published, scaling against the ideal line, the loss curve of every run with method and
GPU filters, quality per adapter with the gate's decisions, serving latency per setup and level, and cost. Every
number on it names its file and pointer (`data-src`, `data-ptr`); `tests/test_n61_site.py` resolves each one and
fails on any digit it cannot trace. The page is static: no script, font or request from anywhere.

![The dashboard's threshold table](docs/assets/dashboard.png)

## Run it

On a laptop, CPU only, no network after the first `uv sync`:

```bash
uv sync                # Python 3.11, the CPU torch wheels, ibench pinned to a tag
make smoke             # the CPU smoke pipeline on the committed fixture: prep, a 2-step train on a tiny model, eval, registry
make test              # the full test suite (it includes the CPU pipelines of every GPU step)
make site              # rebuild site/index.html from committed results; make site-check fails on a stale page
make diagrams          # rebuild the three SVG diagrams
```

The GPU steps run on Kaggle from the notebooks in `notebooks/kaggle/`, each pinned to a git tag and the
pre-registration's sha256; [docs/kaggle.md](docs/kaggle.md) has the steps. A run's results zip comes back through
`make land` (or `land-n31`, `land-n41`, `land-n51`), which checks it against the tag before anything is committed.

## Limits

- One model (1.5B, plus a 0.5B memory probe), one task, one synthetic dataset; the gain may not carry to other
  data.
- One run per configuration in each measured session, one Kaggle T4 type, one vLLM version (`0.34.0`), one adapter
  rank and target set.
- Two GPUs over PCIe in one machine; no multi-node training.
- Serving latency is client-side, from the inference-bench load generator on the same host's CPUs, with a fixed
  64-token output; the adapters' answers end earlier, so per-token latency is not reported for them.
- The corrupted adapter is one corruption (seeded noise); the gate runs on held-out data, not live traffic.
- The QLoRA adapter was trained against the four-bit base and evaluated on the fp16 base.

## What it cost

$0 across five Kaggle sessions on the free tier, logged in the [compute log](docs/compute-log.md): the first stopped
before training on a library version (0.17 h) and was logged, not used; the four measured sessions took 2.46, 1.685,
2.844 and 1.228 hours.

## Architecture

![System design, the decision view: how to train, how to know an adapter is better, how to serve it, with each trade-off and outcome](docs/assets/system-design.svg)

The system design above is the decision view, for a PM or AI architect: each decision from training to serving, the options weighed and what the runs showed. Solid boxes are built and tested here on Kaggle T4 GPUs or a laptop; dashed boxes are not built.

How it is built, the build view for engineers: the components on the Kaggle notebook, GitHub and the laptop, the interfaces between them, the data and the pinned versions.

![How it is built: the Kaggle notebook on two T4s, GitHub and the laptop, with interfaces and data](docs/assets/architecture.svg)

How one held-out row flows from prompt to verdict:

![Data flow: a held-out row through generation, SQLite, scoring, the promotion rule and serving](docs/assets/dataflow.svg)

## Walkthrough

![Walkthrough: the CPU smoke pipeline, the dashboard check and the dashboard](docs/assets/walkthrough.gif)

How it was recorded is in [docs/walkthrough.md](docs/walkthrough.md).

## More

- [Case study](docs/case-study.md) and [how I built it](docs/how-i-built-it.md)
- [PRD](Train%20to%20Serve%20PRD.md) and [Tech Spec](Train%20to%20Serve%20Tech%20Spec.md)
- [Pre-registration](docs/prereg.md), [decisions](docs/decisions.md), [lessons](docs/lessons.md),
  [changelog](changelog.md), [data card](DATA_CARD.md)

Licence: Apache-2.0. Adapters and model weights are not published; the recipe and the results are.
