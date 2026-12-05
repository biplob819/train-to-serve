# Pre-registration

Written and committed before the first measured run. Values are filled by the owner; the build does not start measured runs until every threshold below is a number.

- 2-GPU scaling efficiency of at least 70% of ideal (or the page explains why not).
- The tuned adapter beats the base model by at least 5 points (0-100) on the held-out metric.
- Multi-LoRA serving adds no more than 20% to p50 latency against the base model alone.
- A seeded rerun reproduces the final held-out metric within 1 point (0-100).
- Held-out metric: execution accuracy (0-100) on the gretelai/synthetic_text_to_sql test split, filtered to rows whose gold SQL runs in SQLite, minus query rows whose gold result is empty or all-NULL (D-7), minus data-changing rows whose gold SQL leaves the database unchanged (D-8); the other data-changing and schema-changing rows stay, scored by the database's end state (D-6).
- Promotion rule: an adapter becomes default only if its gain over the base is at least 5 points, the 95% paired bootstrap confidence interval of the gain excludes zero, and the share of outputs that parse as valid SQLite (prepare against the row's schema, D-6) drops no more than 2 points below the base.
- If a threshold fails, the page says so.

Committed on: 2026-12-05 (repeatability, held-out metric and promotion lines added by the owner 2026-12-05, before any measured run; held-out filter narrowed by the owner, D-7, 2026-12-05, and D-8, 2026-12-06, before any measured run) · git SHA of this commit is the prereg reference.
