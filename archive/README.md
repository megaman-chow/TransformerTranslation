# Archive

Legacy experiment code kept for reference. These scripts target checkpoints
and tokenizers that were removed to reclaim disk space; they are not part of
the active pipeline and may need their original artifacts restored (or
retraining) to run.

- `train.py` / `translate.py` — original OPUS-small encoder-decoder baseline
- `train_fast.py` / `translate_fast.py` — fast-config variant
- `train_gpt.py` / `generate_gpt.py` — decoder-only GPT experiment
  (`src/model_gpt.py`, `src/dataset_lm.py` remain in `src/` for reuse)
- `train_model_a.py`, `test_model_a.py` — Model A variant
- `train_manager.py`, `train.bat` — session manager for the GPT run
- `audit.py`, `explore_db.py`, `diagnose_opus_translation.py`,
  `test_*.py` — one-off diagnostics
- `config*.py` — legacy configs (`config_big.py`, `config_improved.py`,
  `config_xl.py` remain at the project root)
- `tokenizers_*/` — tokenizers for the removed checkpoints

Paths inside these scripts assume the project root as the working directory.
