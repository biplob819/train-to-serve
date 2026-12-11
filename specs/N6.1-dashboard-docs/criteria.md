# N6.1 acceptance criteria

- TS-06: `make site` builds `site/index.html` from git-tracked files under `results/` and `docs/compute-log.md` only,
  with no external request, and the committed page equals a fresh build. Every number in its visible text names its
  source file and pointer, and a test resolves each one with its own reader and checks the shown text; a digit
  outside a traced number or a `<code>` identifier fails. The page shows every pre-registered verdict as published,
  the N5.1 serving FAIL among them, scaling against the ideal 2x, loss curves per run with method and GPU filters,
  quality per adapter with the promotion decisions, serving latency per setup and level, and cost. The diagrams
  (system design first, the experiment and the data flow) are committed and rebuildable, with no ids, commands,
  module names or repo paths in their visible text. `.github/workflows/pages.yml` deploys `site/` and nothing else.
  The README, docs/case-study.md, docs/how-i-built-it.md and portfolio.yml quote only numbers found in committed
  results or the compute log (whole-number match, a test catches an invented number). portfolio.yml (kind
  case-study since 2026-12-11, D-26; open-source before) has the site's story parts with every label quoted and each metric keeping its qualifier, meets the
  owner's eight page rules of 2026-12-11, and passes the portfolio CLI's `validate` against a scratch copy of the
  site. The walkthrough GIF is real output made locally with no GPU, or a documented placeholder. Proofs:
  - logical: every number on the committed page is traced to a committed result and the page is a fresh build.
  - contract: README, case study, how-i-built-it.md and portfolio.yml quote only numbers from committed sources.
  - safety: the site builder refuses a source outside results/ and the compute log, or one git does not track.
- The whole suite stays under the 4-minute gate time; every earlier node's test still passes.
