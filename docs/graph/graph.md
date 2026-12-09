# Build graph

Source of truth for build-node dependencies. A node may start only when every node in its `Depends on` cell is green (all its rows in `catalog.tsv` are green). No cycles.

| Node | Title | Depends on | Verified by | Deliverable |
| --- | --- | --- | --- | --- |
| **W0.1** | Repository, harness and prereg | — | node_converge + verifier | Repo, CI, harness self-tests, LICENSE, PRD, Tech Spec, docs/prereg.md, dataset chosen with licence checked |
| **N1.1** | CPU smoke pipeline | W0.1 | node_converge + verifier | prep → 2-step train on a tiny model → eval stub → run registry |
| **N2.1** | 1-GPU LoRA baseline | N1.1 | node_converge + verifier | Loss curve and held-out score on Kaggle |
| **N3.1** | 2-GPU scaling | N2.1 | node_converge + verifier | DDP run (D-15; amended from FSDP or DeepSpeed ZeRO); scaling efficiency vs ideal 2x; memory per GPU |
| **N4.1** | LoRA vs QLoRA | N2.1 | node_converge + verifier | Memory, speed and quality table (full fine-tune of the smallest model if it fits) |
| **N5.1** | Promotion and multi-LoRA serving | N3.1, N4.1 | node_converge + verifier | Promotion rule blocks a bad adapter; multi-LoRA latency overhead measured with ibench |
| **N6.1** | Dashboard and docs | N5.1 | node_converge + verifier | Pages dashboard, README, walkthrough GIF, diagrams, portfolio.yml |

