# Draft: Amendment 3 for docs/prereg.md (N5.1), not yet the owner's

This is a draft. It is not part of docs/prereg.md, so every other node's prereg check still passes. Every slot that sets a threshold or a choice is `OWNER TO SET`. The owner's answers to the open decisions in specs/N5.1-promotion-multilora/spec.md (OD-1 to OD-13) fill the slots; the filled section is then appended to docs/prereg.md word for word and this file is removed. Every measured N5.1 step refuses until then. The slot forms the guard reads are in spec.md, "Slot forms". The builder's recommendation is in brackets after each slot, for the owner to accept or change; it is not a value.

## Amendment 3: N5.1 promotion gate and multi-LoRA serving

The prereg's promotion rule (gain at least 5 points, 95% paired bootstrap CI excluding zero, valid-SQL drop at most 2 points) and its serving line ("Multi-LoRA serving adds no more than 20% to p50 latency against the base model alone") are unchanged; these slots say which adapters, bad adapter, setups, workload and measurements they apply to in the N5.1 session.

- **Candidates**: OWNER TO SET (recommended, OD-1 a: run-a (N2.1 run-a), run-2gpu (N3.1 run-2gpu), run-qlora (N4.1 run-qlora))
- **Bad adapter**: OWNER TO SET (recommended, OD-2 a: noise from run-a)
- **Bad adapter kept**: OWNER TO SET (recommended, OD-3 a: recipe only, no weights zipped)
- **Promotion rule**: OWNER TO SET (recommended: the prereg's rule, each candidate and the bad adapter against the base pass of the same session and engine)
- **Default rule**: OWNER TO SET (recommended, OD-4 a: highest execution accuracy among promoted)
- **Adapters on Kaggle**: OWNER TO SET (recommended, OD-5 a: the N2.1, N3.1 and N4.1 kernels' saved outputs attached as inputs, each adapter checked by sha256 against its committed train summary)
- **Setups**: OWNER TO SET (recommended, OD-6 a: base, single, multi, base-again)
- **Served adapters**: OWNER TO SET (recommended: single: run-a; multi: run-a, run-2gpu, run-qlora)
- **Workload**: OWNER TO SET (recommended, OD-7 a: held-out prompts in committed order, 64 output tokens, greedy, ignore_eos)
- **Concurrency levels**: OWNER TO SET (recommended, OD-8 a: 1, 4, 16)
- **Requests and repeats**: OWNER TO SET (recommended, OD-9 a: 64 measured requests and 8 warm-up per level, 3 repeats)
- **Latency metric**: OWNER TO SET (recommended, OD-10 a: e2e, p50 pooled over the repeats)
- **Overhead threshold**: OWNER TO SET (the prereg's line says 20%; recommended: at most 20%)
- **Threshold applies to**: OWNER TO SET (recommended, OD-11 a: every level)
- **Failed requests**: OWNER TO SET (recommended, OD-12 a: a level with any failed request is invalid)
- **Kaggle hours**: OWNER TO SET (recommended, OD-13 a: one free Kaggle session on GPU T4 x2, one GPU used, after the pre-run review: about 1.1-1.7 h expected, capped at 5.92 h by the step budgets)

Amendment committed on: (filled when the owner's answers are committed, before any measured N5.1 run)
