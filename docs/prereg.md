# Pre-registration

Written and committed before the first measured run. Values are filled by the owner; the build does not start measured runs until every threshold below is a number.

- 2-GPU scaling efficiency of at least 70% of ideal (or the page explains why not).
- The tuned adapter beats the base model by at least 5 points (0-100) on the held-out metric.
- Multi-LoRA serving adds no more than 20% to p50 latency against the base model alone.
- If a threshold fails, the page says so.

Committed on: 2026-12-05 · git SHA of this commit is the prereg reference.
