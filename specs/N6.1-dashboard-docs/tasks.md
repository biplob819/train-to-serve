# N6.1 tasks

1. Spec, criteria, tasks, RUN-STATE; `node_start.py N6.1 --mark-building` says GO.
2. Failing tests first: tests/test_n61_site.py (provenance of every number, drift, sections, verdicts, charts, no
   external request, the builder's refusals), tests/test_n61_docs.py (diagrams, the whole-number lookup and its
   negative cases, README, walkthrough, portfolio shape, case study headings), tests/test_n61_page.py (the owner's
   eight page rules), tests/test_n61_pages.py (the Pages workflow). Commit them failing with the log in RUN-STATE.
3. Build `t2s.site`, `t2s.diagrams`, Makefile targets `site`, `site-check`, `diagrams`; build and commit `site/` and
   the SVGs.
4. README, docs/case-study.md, docs/how-i-built-it.md, portfolio.yml, .github/workflows/pages.yml.
5. Walkthrough GIF from captured CPU-pipeline output and the dashboard (Pillow outside the repo's environment), and
   dashboard and result screenshots (headless Chrome); docs/walkthrough.md says how they were made.
6. Read-only portfolio CLI checks (`add`, `validate`, `story train-to-serve`) against a scratch copy of the
   Portfolio Site with `PORTFOLIO_SITE` pointing at it.
7. Decision D-24 (the builder's N6.1 design), changelog `[N6.1]`, RUN-STATE, TS-06 proof cell (row stays
   `building` for the verifier); full suite, ruff, `node_converge.py N6.1`; commit per step; no push.
