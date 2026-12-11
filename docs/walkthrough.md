# Walkthrough

![Walkthrough: the CPU smoke pipeline, the dashboard check and the dashboard](assets/walkthrough.gif)

`docs/assets/walkthrough.gif` was recorded on 2026-12-11 on a laptop CPU, with no GPU and no network, from this
repo at the N6.1 commits. Nothing in it is a new measurement. Its four scenes:

1. `make smoke`: the CPU smoke pipeline on the committed fixture (prepare the data, train a tiny model for two
   steps, score it, record it in the run registry). It checks that the path works. Its numbers come from a tiny
   model, say `"simulated": true`, and are not results, so its measured values (loss, gradient norm, learning rate,
   epoch, runtime, rates, execution accuracy and valid-SQL rate) are hidden behind solid blocks.
2. `make site-check`, `make diagrams` and `git status --short`: the committed dashboard and the three diagrams are a
   fresh build of the committed files, and rebuilding them changed nothing.
3. `uv run pytest -q tests/test_n61_site.py tests/test_n61_page.py`: the tests that trace every number on the
   dashboard to its committed file and check the page rules.
4. Two screenshots of the dashboard (`site/index.html`): the pre-registered thresholds as published, and the serving
   latency per setup and level.

How it was made: each command's output was captured to a text file as it ran, and the frames were drawn from those
files with Pillow, run outside the repo's environment (`uv run --with pillow`). Lines are shown as captured, except
that the repo's absolute path is shown as `.`, a library's two-line deprecation warning in the smoke run is cut and
marked `...`, the smoke run's measured values are hidden as above, and long lines are wrapped. The screenshots are
headless-Chrome captures of parts of the dashboard rendered by the dashboard builder itself, cropped to their
content; they are the same images as `docs/assets/dashboard.png` and `docs/assets/result-serving.png`.
