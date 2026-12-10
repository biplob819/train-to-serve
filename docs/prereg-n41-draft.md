# DRAFT: prereg amendment for N4.1 (not in force)

This is a draft. It is not part of docs/prereg.md, and nothing in it binds a run. Every slot is the owner's to set; the builder has filled none. The open decisions behind each slot, with options and the builder's recommendations, are in specs/N4.1-lora-vs-qlora/spec.md ("Open owner decisions", OD-1 to OD-10).

When the owner answers, the section below (with every `OWNER TO SET` replaced) goes into docs/prereg.md as its own section, this file is removed, and the answers are recorded as a decision. Until then every measured N4.1 command (`t2s train` on configs/train/qlora_1gpu.yaml or with `--prereg n41`, `t2s quant-check`, `t2s method-report`) refuses.

How the guard reads the slots (src/t2s/guards.py, src/t2s/methods.py):
- **Model**, **Global batch** and **Steps** must agree with every config of the run (the model name; the first number).
- **Methods** must name each config's method (`LoRA`, `QLoRA`).
- **QLoRA recipe** must name the QLoRA config's quant type (`NF4` or `FP4`), its compute dtype (`fp16`), its double quantization (`double quantization`, or `no double quantization`) and peft's k-bit preparation (`prepare_model_for_kbit_training`, or `no prepare_model_for_kbit_training`).
- Each criterion slot takes one of these forms, or the guard refuses:
  - **Memory criterion**: `reported, not judged`, or `QLoRA peak allocated memory at most N% of LoRA's`
  - **Speed criterion**: `reported, not judged`, or `QLoRA steady tokens/s at least N% of LoRA's`
  - **Quality criterion**: `reported, not judged`, or one or more of these, joined with `; `: `QLoRA minus LoRA execution accuracy: point estimate at least -N points`, `QLoRA minus LoRA execution accuracy: 95% paired CI lower bound at least -N points`, `QLoRA passes the promotion rule against base`
- **Target loss**: `none`, or a loss value, as in Amendment 1.

## Amendment 2: N4.1 LoRA vs QLoRA

- **Methods**: OWNER TO SET
- **Model**: OWNER TO SET
- **QLoRA recipe**: OWNER TO SET
- **Global batch**: OWNER TO SET
- **Steps**: OWNER TO SET
- **LoRA baseline**: OWNER TO SET
- **Repeats**: OWNER TO SET
- **Eval**: OWNER TO SET
- **Memory criterion**: OWNER TO SET
- **Speed criterion**: OWNER TO SET
- **Quality criterion**: OWNER TO SET
- **Target loss**: OWNER TO SET
- **Kaggle hours**: OWNER TO SET
