# N6.1: Dashboard and docs

## Problem
The PRD's "Dashboard" section, Tech Spec section 6 and M6, and CLAUDE.md's deliverables ask for a static results
dashboard on GitHub Pages, a README with a walkthrough GIF and the dashboard link, architecture and data-flow
diagrams, docs/case-study.md, docs/how-i-built-it.md and portfolio.yml (built / cut / later with sources). Every
result is already committed (N2.1 to N5.1). This node presents them, pass and fail as published, and measures
nothing new. CLAUDE.md: every number traces to results/.

## Scope
Delivers:
- `t2s.site` and `make site` / `make site-check`: one self-contained `site/index.html` (no script, font or request
  from anywhere), built only from files git tracks under `results/` and from `docs/compute-log.md`. Sections, after
  Tech Spec section 6 and the PRD: overview with every pre-registered verdict as published (the N5.1 serving FAIL
  among them), scaling (throughput 1 vs 2 GPUs against the ideal 2x line, memory per GPU, time to target loss),
  training runs (loss curves per run with method and GPU-count filters in CSS only), quality (execution accuracy
  per adapter against base, the promotion decisions and the default marked, LoRA vs QLoRA), serving (latency per
  setup and level against base, the overhead and its verdict), cost (device-hours and time to target loss per run,
  the Kaggle sessions and their $0 cost from the compute log).
- Number provenance, as in gpu-cluster-scheduler's N6.1: every number in the page's visible text sits in an element
  with `data-src` (a git-tracked file under `results/`, or `docs/compute-log.md`), `data-ptr` (a JSON pointer; for
  `.jsonl` the first segment is the line), optional `data-agg` and `data-scale`, and `data-fmt`. Identifiers are in
  `<code>`. A test resolves every element with its own reader and fails on a digit anywhere else; charts carry their
  scale so a test re-derives each series from the file. The committed page equals a fresh build.
- `t2s.diagrams` and `make diagrams`: `docs/assets/system-design.svg` (the train, evaluate, promote and serve path;
  solid = built and tested here on Kaggle T4s, dashed = not built), `docs/assets/architecture.svg` ("How the
  experiment is built") and `docs/assets/dataflow.svg`; rebuilt and checked by a test.
- `.github/workflows/pages.yml`: deploys the committed `site/` folder as it is (no build step) on push to main.
  Enabling GitHub Pages is the owner's setting; this node changes no repo setting and calls no GitHub API.
- README rewritten: what it is, results at a glance with every verdict, how to run it, limits, cost, the dashboard
  (goes live when Pages is enabled), diagrams and walkthrough.
- docs/case-study.md (the portfolio page body, the site's four fixed headings), docs/how-i-built-it.md (from the
  repo's records), docs/walkthrough.md and docs/assets/walkthrough.gif (real output from the CPU pipeline and the
  dashboard, made locally with no GPU, or a documented placeholder), screenshots of the dashboard.
- portfolio.yml (kind open-source; case-study from 2026-12-11, D-26), filled only from committed results, the compute log, decisions and lessons.

The owner's rules for the portfolio page (2026-12-11), each with a test:
1. No decision or lesson ids, make targets, module names or repo paths in any rendered text (portfolio.yml story,
   evals, improvements, monitoring, learnings, alt text, captions), in docs/case-study.md, or in the visible text of
   any SVG. `priorities[].source` is not rendered and may keep ids.
2. Every label in portfolio.yml is a quoted YAML string; a test loads it and checks each metric label keeps its
   qualifier and has no stray keys.
3. The headline is the most useful true result; failures stay prominent in metrics and evals; N5.1's serving FAIL is
   clearly visible.
4. A short "what the results show" line for someone deciding how to train and serve adapters, only from published
   results, no overclaiming.
5. Lessons in plain operational words, with no orchestration, session or reviewer jargon.
6. docs/how-i-built-it.md, linked from `links.howBuilt`.
7. The system design diagram is the first image of the Architecture section; the experiment diagram stays as "How
   the experiment is built". Nothing implies production scale.
8. A caveat word appears once at the top, then in lowercase; never in capitals.

Every number in the dashboard, README, case study, how-i-built-it.md and portfolio.yml traces to a committed results
file or the compute log. The docs check matches whole numbers: a shown number must equal a whole number in a
committed summary file (results/**/*.json or the compute log) or that number rounded to the shown decimals (a percent
also as a ratio). Per-request and per-row files are not in the corpus (they would match almost anything); the
changelog is not a source.

Does not deliver: enabling GitHub Pages or any repo setting, a push or a tag, `portfolio add` or `publish` against
the real Portfolio Site (read-only checks against a scratch copy only), any GPU or Kaggle run, any new measurement.
