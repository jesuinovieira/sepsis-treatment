# Workstream 3: EHR2Path model extraction

Owner: (colleague). This folder is yours; organize it as you see fit.
Upstream code is a git submodule at `third_party/EHR2Path`; our changes live here, not there.

## What the proposal asks for, in order

1. **Port off Unsloth.** In the text-only 24 h variant, replace `FastLanguageModel` with
   `transformers` + `peft` (4-bit nf4 base, LoRA r=16 on the seven projection modules).
   Scope: `train_text_model.py` and `iterative_inference.py` only. Skip the summarizer,
   summary embeddings, masked-attention patch, ED/ward pathways, outcome fine-tuning.
2. **Correctness gate.** Load the released text-only adapter
   (`train_qwen_5000_v2_weight_24h_1M_clean`) and reproduce the paper's next-step validation
   metrics on the authors' split. Nothing downstream starts until this matches.
   Record the outcome in `docs/decisions.md`.
3. **Cohort-restricted extraction.** Patch `extract_patient_data.py` to filter `icustays` to
   our sepsis `stay_id`s before the heavy joins, then `generate_dataset.py --mode text_model`.
   The `stay_id` list comes from workstream 1 (`processed_dir(mode) / "cohort.parquet"`).

Later (not in this first step): decode-time action conditioning, state pruning check,
counterfactual dose check, `predict(state, action) -> next_state` wrapper.

## Output the later stages need

- A reproducible environment (`pyproject.toml` extra or `environment.yml`) with no Unsloth.
- The EHR2Path text dataset for the cohort under `processed_dir(mode) / "ehr2path"`.
- A short note in `docs/decisions.md`: adapter used, metrics reproduced (yes/no, numbers),
  upstream commit hash.

## Reminders

- Use the authors' train/val/test split: the released model has seen every training patient.
- Develop against the demo. The demo has no MIMIC-IV-Note; the text-only variant does not
  need it, which is one reason we picked that variant.
- Do not run extraction on full data from inside any AI tool (see `CLAUDE.md`).
