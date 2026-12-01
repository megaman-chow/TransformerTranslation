# Improved Transformer Translation Model

This is the broader-corpus translation run. It uses a reproducibly sampled
100K subset of Helsinki-NLP OPUS-100, whose training data includes multiple
domains and conversational text. The official validation split selects the
checkpoint. The official test split was evaluated once after training and is
not used to select or tune the checkpoint.

## Model Comparison

### Original Model (config.py)
```
Architecture:
- d_model: 256
- Encoder layers: 3
- Decoder layers: 3
- Attention heads: 8
- d_ff: 1024
- Parameters: ~17.8M

Dataset:
- OPUS small: 50K training samples
- Vocab size: 16K
- Max seq length: 128

Training:
- Batch size: 16
- Learning rate: 1e-4
- Epochs: 10
- Warmup steps: 500

Results:
- Best BLEU: 12.14 (epoch 7)
- Best val loss: 3.4410
```

### Completed from-scratch model (`config_improved.py`)
```
Architecture:
- Pre-norm encoder-decoder Transformer with scaled dot-product attention
- d_model: 384; 4 encoder and 4 decoder layers; 8 heads; d_ff: 1536
- Tied target embedding/output weights; approximately 28.85M parameters
- Fresh random initialization; no pretrained model or translation weights

Data and tokenization:
- Helsinki-NLP OPUS-100 English–French training split, reproducible 100K-pair sample
- Official validation split, up to 2K pairs; official test split evaluated once
- Separate byte-level BPE tokenizers trained from this run's corpus, vocab 16K
- Maximum sequence length: 192

Training:
- Batch size: 16 on CUDA (4 on CPU), AdamW, peak LR 3e-4, 2K-step warmup
- Label smoothing 0.05, gradient clipping 1.0, BF16 on CUDA
- 30 epochs planned; resumable latest and best-by-validation-loss checkpoints
- Progress, validation, best-checkpoint, completion, and failure notifications sent to Telegram

Completed run: 30 epochs; best checkpoint is epoch 19 (validation loss 3.7027; validation
BLEU 17.89). One-time evaluation on all 2,000 official test examples scored BLEU 18.32
and chrF 43.15. A smoke test translated “Hello, how are you?” as “Bonjour, comment
êtes-vous ?”. Sampled test translations still show substantial grammar and adequacy errors;
this is a scratch-trained baseline, not a production-ready or state-of-the-art system.
The test score is reported for reference only and must not be used for further model selection.
```

## Key Improvements

1. **Broader data**: OPUS-100 contains conversational examples missing from the
   Bible-heavy OPUS-small subset.
2. **Larger model**: 384-dim with four encoder and decoder layers.
3. **Training safeguards**: shuffled batches, correct warmup timing, dynamic
   padding, and resumable latest checkpoints.

## Usage

### Train the improved model
```powershell
python train_improved.py
```

### Translate with improved model
```powershell
.\venv\Scripts\python.exe translate_improved.py --sentence "Hello, how are you?"
```

`translate.py` still loads the original model and its own checkpoint. Use
`translate_improved.py` to load the OPUS-100 checkpoint and tokenizer.

### Compare models
```powershell
# Original model
python translate.py --sentence "Hello, how are you?"

# Improved model
python translate_improved.py --sentence "Hello, how are you?"
```

## File Structure

- `config_improved.py` - Improved configuration
- `train_improved.py` - Training script for improved model
- `translate_improved.py` - Translation script for improved model
- `evaluate_opus100_test.py` - One-time held-out test BLEU/chrF and sample evaluation
- `src/dataset_improved.py` - Dataset loader for OPUS-100
- `src/model.py` - Shared model implementation (with fixed decoding)
- `checkpoints_improved/` - Improved model checkpoints
- `tokenizers_improved/` - Improved model tokenizers

## Notes

- The improved model takes longer to train due to the larger model and data.
- VRAM use depends on batch sequence lengths; reduce `BATCH_SIZE` in
  `config_improved.py` if needed.
- If you run out of VRAM, reduce BATCH_SIZE in config_improved.py
