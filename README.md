# Train to Serve

Fine-tune a small open model with LoRA on 1 vs 2 GPUs, measure how well training scales, gate quality with EvalKit, and serve several adapters from one vLLM server.

**Status:** in build. Built node by node with [Build Harness](https://github.com/biplob819/build-harness); progress is in [docs/graph/graph.md](docs/graph/graph.md). Results, the dashboard and the walkthrough appear here as each node ships. No numbers are published until they come from committed results.

- [PRD](Train%20to%20Serve%20PRD.md)
- [Tech Spec](Train%20to%20Serve%20Tech%20Spec.md)
- [Pre-registered thresholds](docs/prereg.md)
- Dashboard (once live): https://biplob819.github.io/train-to-serve/

Small-scale and hands-on by design: single node, one or two small GPUs, synthetic load. Anything simulated is labelled simulated.

Licence: Apache-2.0.
