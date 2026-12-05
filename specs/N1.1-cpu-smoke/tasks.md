# N1.1 tasks

1. Spec, criteria, tasks, RUN-STATE; `node_start.py N1.1 --mark-building` says GO.
2. Add dependencies (torch CPU, transformers, peft, accelerate, datasets, numpy, pyyaml) with `uv add`.
3. Write the failing tests: data (filter, split, hash), scorer and sandbox, promotion truth table, registry round-trip and append-only, end-to-end smoke.
4. Build `src/t2s/{data,train,evaluate,promote,registry,cli}.py`, configs, Makefile until they pass.
5. Mutate the code under each proof, confirm the proof fails, restore.
6. Fill the TS-01 proof cell (row stays `building`), decisions, changelog `[N1.1]`, RUN-STATE.
7. `node_converge.py N1.1` passes; commit locally. Hand off to the verifier.
