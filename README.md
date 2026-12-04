# TransformerTranslation

A from-scratch English→French Transformer machine translation system, trained
on a single consumer GPU (RTX 4060 Laptop, 8 GB VRAM). No pretrained weights —
model, tokenizers, and pipeline are all trained in this repo.

**Current status:** the `_xl` model (full OPUS-100, ~1M pairs, 32K vocab,
~77M params) is training now. The previous `_big` run scores **BLEU 25.91 /
chrF 51.80** on the held-out OPUS-100 test set.

## Results

| Run | Data | Vocab | Params | Val BLEU | Test BLEU | Test chrF |
| --- | --- | --- | --- | --- | --- | --- |
| `_improved` (v3) | 100K pairs | 16K | 28.9M | 17.89 | 18.32 | 43.15 |
| `_big` | 500K pairs | 16K | 60.5M | 25.52 | **25.91** | **51.80** |
| `_xl` | ~1M pairs (full) | 32K | 76.9M | *training* | — | — |

Test scores are single-shot evaluations on all 2,000 official OPUS-100 test
pairs and are never used for checkpoint selection.

## Quickstart

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Translate a sentence (beam search, width 4):

```powershell
.\venv\Scripts\python.exe translate_big.py --sentence "I would like a coffee, please"
# EN: I would like a coffee, please
# FR: J'aimerais un café, s'il te plaît.
```

Use `--beam 1` for greedy decoding, `--alpha` to tune the length penalty.
`translate_xl.py` and `translate_improved.py` target the other checkpoints.

## Training

Each model variant is a self-contained trio: `config_*.py` → `train_*.py` →
`translate_*.py` / `evaluate_*.py`, with artifacts in matching
`checkpoints_*/` and `tokenizers_*/` directories.

```powershell
# Resume or start the current run (xl)
.\venv\Scripts\python.exe train_xl.py

# Or via the auto-resume launcher (file-locked, logs to logs/)
.\resume_translation_training.ps1
```

Training checkpoints every epoch (`latest.pt` for resume, `best.pt` by
validation loss) and supports early stopping. Telegram notifications are
optional — set `TELEGRAM_BOT_TOKEN` and `CHAT_ID` in `.env`.

## Model

Pre-norm encoder–decoder Transformer with scaled dot-product attention,
trained from random initialization:

- Tied target embedding / output weights
- Byte-level BPE tokenizers trained per-run from the training corpus
- BF16 autocast, AdamW, linear warmup, label smoothing, gradient clipping
- Dynamic padding per batch; resumable RNG state in checkpoints

Architecture progression: 256d/3+3 layers → 384d/4+4 → **512d/6+6** (`_xl`).

## Project layout

```
config_*.py / train_*.py / translate_*.py / evaluate_*.py   per-variant pipeline
src/model_scratch.py        Transformer implementation (pre-norm, SDPA, beam search)
src/dataset_improved.py     OPUS-100 dataset + tokenizer management
src/telegram_notifier.py    optional training notifications
src/datasets/               market-state dataset (BTC model)
src/models/                 modern causal Transformer (RMSNorm/RoPE/GQA/SwiGLU)
docs/                       research blueprints and model guides
archive/                    legacy experiment code (see archive/README.md)
logs/                       training logs (gitignored)
checkpoints_*/, tokenizers_*/   per-run artifacts (checkpoints gitignored)
```

## Roadmap

1. **Translator** — `_xl` run in progress; iterate on data/architecture until
   quality is good enough for real use.
2. **BTC / market-state model** — paired A/B experiment per
   `docs/BTC_Market_State_AB_Comparison_Blueprint.txt`:
   - `train_btc.py` + `config_btc*.py`: one trainer, variant selected via
     `BTC_CONFIG` env var. Model A (`config_btc`, mode `none`) reserves
     zeroed oscillation slots; Model B (`config_btc_b`, mode `real`) adds
     35 causal oscillation features (5 scales × amp/phase/period/SNR/
     valid) from `src/features/oscillation_state.py`.
   - Ablation/null configs ready per blueprint §13: `config_btc_b2`
     (phase-only), `config_btc_b3` (scalars-only), `config_btc_b5`
     (quality-only), `config_btc_n1` (shuffled slots), `config_btc_n2`
     (surrogate-derived features). All keep identical input width (95:
     60 market + 35 oscillation slots) and parameter count — only
     information content changes.
   - Multi-timeframe features (`src/features/multi_timeframe.py`):
     causal 5m/15m/1h bar aggregates (returns, vol, momentum, range,
     body, volume change, RSI) joined as-of onto the 1m grid — 24 extra
     market features, information-cutoff safe.
   - Regime/symbolic-state channels (`src/features/regime_state.py`):
     causal volatility/trend/direction/momentum regime codes — the
     discrete-state channel from blueprint sections 4-5/17.
   - Detector qualification lives in `experiments/`: synthetic recovery
     benchmark (`oscillation_benchmark.py`), null-gate + prefix-invariance
     leakage tests (`oscillation_gates.py`), and the paired walk-forward
     comparison with block-bootstrap CIs (`eval_btc_ab.py`), and
     expanding-window fold training (`walk_forward_btc.py`).
   - `experiments/run_btc_queue.sh` runs the whole matrix sequentially
     (B1 → paired eval → N1/N2 nulls → B2/B3/B5 ablations) with per-config
     done-markers, so the full §13 experiment set needs one launch.
   - Processed feature frames are cached to `cache/` (content-keyed on DB
     mtime + feature params), so repeat runs skip the ~2min feature pass.
   Both use 1m BTC OHLCV from `btc_unified.db`, chronological splits with
   embargo, and multi-task heads for 5/15/60-minute returns, direction, and
   volatility.

See `TRAINING_MANAGER.md` for ops details and `docs/` for design notes.

## License

MIT — see [LICENSE](LICENSE).
