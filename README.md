# English-to-French Transformer from Scratch

A PyTorch encoder–decoder Transformer trained on the configured OPUS English–French dataset.

## Setup

```powershell
cd C:\Users\ojoch\CascadeProjects\transformer-translation
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick smoke test

To verify everything works quickly, edit `config.py` and lower:

```python
MAX_TRAIN_SAMPLES = 5_000
MAX_VAL_SAMPLES = 500
NUM_EPOCHS = 2
```

Training reserves a reproducible validation subset from the training split and
keeps the dataset test split out of checkpoint selection. The tokenizer is fit
only on the training subset; cached tokenizers are rebuilt when their manifest
does not match the selected training data and model settings.

## Train

```powershell
python train.py
```

The first run downloads the configured OPUS English–French dataset and trains
two BPE tokenizers, then trains the model. Batches are padded dynamically to
their longest sequence to reduce wasted computation. The revised run uses
`tokenizers_opus_v2/` and `checkpoints_opus_v2/`, preserving earlier artifacts.

## Translate a sentence

```powershell
python translate.py --sentence "Hello, how are you?"
```

## Hardware expectations

- This config targets a single consumer NVIDIA GPU. If you run out of VRAM, lower `BATCH_SIZE` or `D_MODEL` in `config.py`.
- Larger runs require significant compute. For learning, start with the smoke-test settings above.

## Project layout

Each model variant has its own `config_*.py`, `train_*.py`, `translate_*.py`,
`checkpoints_*/`, and `tokenizers_*/` directory. The naming suffix identifies
the variant:

| Suffix | Script | Checkpoints |
| --- | --- | --- |
| (none) | `train.py` / `translate.py` | `checkpoints_opus_v2/` |
| `_fast` | `train_fast.py` / `translate_fast.py` | `checkpoints_fast/` |
| `_gpt` | `train_gpt.py` / `generate_gpt.py` | `checkpoints_gpt_v2/` |
| `_model_a` | `train_model_a.py` | `checkpoints_model_a/` |
| `_improved` | `train_improved.py` / `translate_improved.py` / `evaluate_opus100_test.py` | `checkpoints_opus100_scratch_v3/` |
| `_big` | `train_big.py` / `translate_big.py` / `evaluate_big.py` | `checkpoints_big/` |
| `_xl` | `train_xl.py` / `translate_xl.py` / `evaluate_xl.py` | `checkpoints_xl/` |

Supporting files:

- `docs/` — research blueprints, model guides, and design notes
- `logs/` — training logs (`train_manager.py` writes `logs/training.log`;
  `resume_translation_training.py` writes `logs/training_improved.log`)
- `train.bat` / `train_manager.py` — session manager for the GPT run
- `resume_translation_training.ps1` / `.py` — auto-resume launcher for the
  OPUS-100 improved run
- `TRAINING_MANAGER.md`, `TELEGRAM_NOTIFICATIONS.md` — ops documentation
