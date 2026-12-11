# N6.1 run state

**Now:** TS-06 is green after the fresh verifier's PASS (re-check at cb189f4). Nothing was measured in this node; it presents the committed results of N2.1 to N5.1. The owner approved GitHub Pages on 2026-12-11 (D-25); the orchestrator enables it before the push.

## What the page says (for the verifier)
- Headline: `+8.02 points`, the held-out execution accuracy gain of `run-a` over the base (62.75 to 70.77), against
  at least 5 pre-registered (pass); its note names the 6.71 to 9.36 interval and says multi-LoRA serving failed.
- First metric and a failed eval: multi-LoRA `+138.4% to +331.3%`, against at most 20% (fail). The README's results
  table and the dashboard's threshold table list the serving fail first; five passes follow.
- The "what the results show" line is the same text in portfolio.yml (impact), the README and the case study
  (tests/test_n61_page.py).

## History
- 2026-12-11: spec, criteria, tasks from the PRD ("Dashboard"), Tech Spec (sections 6 and 8, M6), CLAUDE.md
  deliverables, catalog row TS-06 and the owner's page rules of 2026-12-11. Dependency N5.1 green; origin main at
  f648309. Pattern source: gpu-cluster-scheduler's N6.1 (site builder with traced numbers, generated SVGs, page
  rules tests, Pages workflow), reimplemented here, not copied. `node_start.py N6.1 --mark-building`: GO (735b1f3).
- 2026-12-11: tests first (c966cdb): tests/test_n61_site.py, test_n61_docs.py, test_n61_page.py, test_n61_pages.py.
  Against the code before the build, three of the four files could not be collected (`t2s.site` and `t2s.diagrams`
  did not exist) and the Pages tests failed on the missing workflow (`ts-n61/tests-first.log` in the session
  scratchpad).
- 2026-12-11: the build (46a2bc6, 749a814, the walkthrough commit): `t2s.site` and `t2s.diagrams`, Makefile targets
  `site`, `site-check`, `diagrams`; `site/index.html` (308 traced numbers) and the three SVGs; README, case study,
  how-i-built-it.md, portfolio.yml, walkthrough.md and the GIF, dashboard and result screenshots; the Pages workflow.
  Test corrections after the tests-first commit, each an expectation that was wrong, not a weaker check: a test value
  of 0.8493 is the correct four-decimal rounding of 0.849269..., so the wrong-rounding case is now 0.8494 (and a case
  asserts 0.8493 is sourced); hyphenated names such as `run-2gpu` are identifiers in the docs number check;
  "multi-node" is not the workflow word "node"; RLHF is an acronym, not shouting.
- 2026-12-11: break pass on the owner's page rules and the provenance (scratch script `ts-n61/breaks.py`, each break
  applied alone to the real file, the four N6.1 test files run, the file restored; log `ts-n61/breaks.log`). Caught:
  an id in a learning, a repo path in a caption, a label in an unquoted flow mapping, a dropped "(fail)" qualifier, a
  headline that is not the gain, invented numbers in the README, the case study and how-i-built-it.md, capitals in
  the case study, reviewer jargon in a lesson, a module name and the word "production" in the system design, a Pages
  artifact wider than `site/`, the serving verdict flipped on the dashboard, a dashboard number written as text, the
  Pages note removed from the README, the system design not first, the serving fail not first in the README. Two
  first-round breaks were not breaks (a replacement number that is itself a committed value, 70.61; a whitespace
  change) and were rewritten as real ones, then caught. The combined contract test caught an invented number in
  walkthrough.md.
- 2026-12-11: the portfolio CLI, read-only, against a scratch copy of the Portfolio Site (`PORTFOLIO_SITE` pointed
  at it, `node_modules` linked, `fetch` stubbed out so no GitHub API call was made): `add` exit 0, `validate` ok
  (14 projects), `story train-to-serve` 23/23 complete. In the generated entry, decision ids and repo paths appear
  only in `priorities[].source`, which the site does not render. The real Portfolio Site is untouched (its git status
  is clean); `publish` was not run.
- 2026-12-11: walkthrough recorded on the laptop CPU (no GPU, no network): `make smoke`, `make site-check`,
  `make diagrams` with a clean `git status`, the provenance and page tests, and two dashboard screenshots. Frames
  drawn with Pillow outside the repo's environment from the captured text (`ts-n61/make_gif.py`); the smoke run's
  measured values hidden, the repo's absolute path shown as `.`.
- 2026-12-11: D-24 (the builder's N6.1 design), changelog `[N6.1]`, TS-06 proof cell. Gates: full suite 2137 passed, 0 skipped, pytest exit 0, 138.0 s under the gate command (`ts-n61/suite.log`); `ruff check .` exit 0.
- 2026-12-11: `node_converge.py N6.1`: PASS, exit 0 (proofs and proofs-run skip: no green row; `ts-n61/converge.log`).
  Dry run with TS-06 green in the working tree only (catalog restored, not committed): proofs PASS (every dimension
  proven), proofs-run PASS (3 proof tests ran and passed, each checked by name), exit 0 (`ts-n61/dry.log`). TS-06
  stays `building`; a fresh verifier flips it.
- 2026-12-11: the final grep found the compute log's "What ran" text quoted verbatim in the dashboard's cost table,
  with a decision id, tags and kernel names. Tests first (a new dashboard test failed on it), then each row is shown
  with a plain label of the builder's; the date, GPU, hours and cost cells stay traced to the log, and the builder
  refuses a log row it has no label for.
- 2026-12-11: fresh verifier: FAIL, one blocker, six minors; more than 45 numbers checked, all correct.
  - Blocker (owner rule 4): "most of it from LoRA itself" holds at concurrency 1 only. From serving.json, one adapter
    is +137.6% of the three adapters' +138.4% at c1, but +135.2% of +331.3% at c4 and +119.6% of +259.5% at c16.
    Corrected in portfolio.yml, the README, the case study and the dashboard, and in the N5.1 RUN-STATE with a dated
    note. A test reproduces the one-adapter share per level and forbids the claim.
  - Minor 1: sign-aware check; the results line, headline and metrics tied to named fields; linked items scoped to
    their file; D-24 reopened.
  - Minors 2 to 6: peak allocated; results line and caveat once on the page; Pages comment; verdict once; legend.
  - Tests first: commit 287157c, 10 failing (`ts-n61/tests-first-review.log`). Test corrections after it, each an
    expectation that was wrong, not a weaker check: the results line ends with the two levels it names (traced to
    serving.json's levels); the QLoRA metric label says "at most 2 points below LoRA" because the file's margin is a
    positive 2; the baseline improvement no longer says "1,000 steps", which its linked file does not hold; "nearly all"
    became "about the whole", because the failure-softening scan rightly reads "nearly" as a softener.
- 2026-12-11: fresh verifier: FAIL at efc4737, on one blocker: "most of it from LoRA itself" was false at c4 and c16. It was fixed in 287157c and cb189f4 with six minors, and the re-check at cb189f4 gave PASS.
  - Every published number is correct.
  - Open follow-up from the re-check, not blocking: numbers in text that is not tied to a results field fall back to the general whole-number check, so coincidental matches can pass. Examples: "0.09" in the README results table, the case study and the rerun monitoring item; "2.75" in the README table; "+38.4%" in the first Impact item. Tie the first Impact item and the monitoring values to their fields, as the results line already is.
  - The owner's Pages approval is recorded as D-25.
  - TS-06 is flipped to green.

- 2026-12-11: follow-up to the owner's review of the live page (D-26): the system design and architecture diagrams looked alike, and the page belongs with the AI builds.
  - Tests first (485a1ee, 7 failing): the decision view's parts and outcomes traced to their results fields (the corrected multi-LoRA wording, no "mostly LoRA itself"), committed numbers only, no versions, files or library names in the system design; the architecture's boundaries, interfaces, data, key technologies and the versions read from the notebooks and pyproject.toml; byte-identical rebuilds; a visible-word Jaccard overlap under 0.15; kind case-study; the captions.
  - One test expectation was wrong and fixed (a capitalised phrase compared against lowercased text); no check was weakened.
  - Commits: 4f77ae5 (system design), 515d830 (architecture), e8ad1e5 (kind, D-26), c26cf6d (captions and README). The data flow SVG is byte for byte unchanged.
  - Overlap: 0.259 before, 0.121 after (architecture against data flow: 0.148).
  - Gates: full suite 2152 passed, exit 0; `ruff check .` exit 0; `make site-check` exit 0; diagrams check exit 0; `node_converge.py N6.1` PASS, exit 0. Both SVGs were rasterised with headless Chrome and inspected: no overlap and no clipping.
  - The portfolio CLI was run read-only against a scratch copy of the Portfolio Site (`PORTFOLIO_SITE` pointed at it, `node_modules` linked, `fetch` stubbed): `add` exit 0 (case-study, shipped), `validate` ok (14 projects), `story` 23/23. A scratch Astro build shows the page as an "AI build" card in "AI builds, scored" (9 of 9) and not under Open source, with both new captions on the project page. The real site is untouched.
