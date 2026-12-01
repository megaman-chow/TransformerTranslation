# Decoder-Only (GPT-style) Language Model

This is a decoder-only Transformer for language modeling, the architecture used by modern LLMs like GPT, Llama, etc.

## Architecture

```
Input tokens
    ↓
Embedding layer
    ↓
Positional encoding (sinusoidal)
    ↓
┌─────────────────────────┐
│  Decoder Layer × 8      │
│                         │
│  Masked Self-Attention  │
│  + Feed Forward         │
│  + Layer Normalization  │
└───────────┬─────────────┘
            ↓
    Output projection
            ↓
    Next token logits
```

## Key Differences from Encoder-Decoder

- **No encoder**: Single stack of decoder layers only
- **No cross-attention**: Only self-attention with causal masking
- **Language modeling objective**: Predict next token given previous tokens
- **Autoregressive generation**: Generate text token by token

## Configuration

```
Model:
- d_model: 384
- num_layers: 8
- num_heads: 8
- d_ff: 1536
- vocab_size: 32K
- max_seq_len: 256
- Parameters: ~45M (estimated)

Dataset:
- WikiText-2 (small scale for fast iteration)
- ~2M training tokens
- Good for experimentation

Training:
- Batch size: 32
- Learning rate: 5e-4
- Epochs: 10
- Warmup steps: 2000
- Evaluation metric: Perplexity
```

## Usage

### Train the GPT model
```powershell
python train_gpt.py
```

### Generate text
```powershell
python generate_gpt.py --prompt "The quick brown fox" --max_tokens 50
```

### With sampling parameters
```powershell
python generate_gpt.py --prompt "Once upon a time" --temperature 0.8 --top_k 50
```

## File Structure

- `config_gpt.py` - GPT model configuration
- `train_gpt.py` - Training script with perplexity evaluation
- `generate_gpt.py` - Text generation with sampling
- `src/model_gpt.py` - GPT model implementation
- `src/dataset_lm.py` - Language modeling dataset loader
- `checkpoints_gpt/` - GPT model checkpoints
- `tokenizers_gpt/` - GPT tokenizer

## Comparison to Other Models

### Original Translation Model (Encoder-Decoder)
- Architecture: Encoder + Decoder
- Task: English → French translation
- Parameters: 17.8M
- Evaluation: BLEU score

### Improved Translation Model (Encoder-Decoder)
- Architecture: Encoder + Decoder (larger)
- Task: English → French translation
- Parameters: 53.46M
- Evaluation: BLEU score

### GPT Language Model (Decoder-Only)
- Architecture: Decoder only
- Task: Next token prediction
- Parameters: ~45M
- Evaluation: Perplexity

## Next Steps

After training the baseline GPT model, you can:

1. **Scale up**: Use WikiText-103 or larger datasets
2. **Modern architecture upgrades**:
   - RoPE (Rotary Position Embeddings)
   - RMSNorm instead of LayerNorm
   - SwiGLU activation
   - KV cache for efficient generation
3. **Better training**:
   - Mixed precision training
   - Better initialization
   - Longer sequences

## Why This Matters

The decoder-only architecture is the foundation of modern LLMs. Understanding this architecture teaches you:
- How GPT, Llama, and other LLMs work
- Autoregressive text generation
- Language modeling objectives
- Scaling laws and training dynamics

This is the architecture you'd extend to build your own small LLM.
