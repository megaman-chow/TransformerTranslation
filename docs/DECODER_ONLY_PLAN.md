# Decoder-Only (GPT-style) Transformer Plan

## Architecture Design

### Key Differences from Encoder-Decoder
- **No encoder**: Single stack of decoder layers only
- **No cross-attention**: Only self-attention with causal masking
- **Language modeling objective**: Predict next token given previous tokens
- **Autoregressive generation**: Same as current decoder's greedy decode

### Architecture Components
```
Input tokens
    ↓
Embedding layer
    ↓
Positional encoding (sinusoidal → later upgrade to RoPE)
    ↓
┌─────────────────────────┐
│  Decoder Layer × N      │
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

### Model Configuration
```
Initial config (similar to improved model):
- d_model: 384
- num_layers: 8 (more layers since no encoder)
- num_heads: 8
- d_ff: 1536
- vocab_size: 32K
- max_seq_len: 256
- dropout: 0.1

Estimated parameters: ~45M
```

## Training Task: Language Modeling

### Dataset Options
1. **Small scale for iteration**: WikiText-2 or PTB (~2M tokens)
2. **Medium scale**: WikiText-103 (~100M tokens)
3. **Large scale**: OpenWebText or similar (~10B tokens)

**Recommendation**: Start with WikiText-2 for fast iteration, then scale.

### Training Objective
- Input: "The quick brown fox"
- Target: "quick brown fox <EOS>"
- Loss: Cross-entropy on next token prediction
- Teacher forcing: Not needed (same input/target shift as decoder)

### Training Differences from Translation
- No validation BLEU (use perplexity instead)
- No encoder-decoder cross-attention
- Simpler data pipeline (single language)
- Can use longer sequences

## Implementation Plan

### Phase 1: Core Architecture
1. Reuse existing components:
   - MultiHeadAttention (already correct)
   - FeedForward (already correct)
   - PositionalEncoding (already correct)
   - DecoderLayer (remove cross-attention)

2. Create new components:
   - GPTDecoder (decoder-only layer without cross-attention)
   - GPTModel (decoder-only transformer)

### Phase 2: Training Infrastructure
1. Dataset loader for language modeling
2. Training loop with perplexity evaluation
3. Checkpointing
4. Text generation interface

### Phase 3: Modern Upgrades (later)
1. RoPE positional encoding
2. RMSNorm instead of LayerNorm
3. SwiGLU activation
4. KV cache for efficient generation
5. Better initialization

## File Structure
```
config_gpt.py              - GPT model configuration
train_gpt.py              - GPT training script
generate_gpt.py            - Text generation script
src/model_gpt.py          - GPT model implementation
src/dataset_lm.py         - Language modeling dataset
checkpoints_gpt/          - GPT checkpoints
tokenizers_gpt/           - GPT tokenizers
```

## Comparison to Current Models

### Translation (Encoder-Decoder)
- Input: English sentence
- Output: French sentence
- Architecture: Encoder + Decoder
- Training: Parallel sentence pairs
- Use case: Translation

### Language Modeling (Decoder-Only)
- Input: Text prefix
- Output: Next tokens
- Architecture: Decoder only
- Training: Continuous text
- Use case: Text generation, foundation for LLMs

## Expected Results

### WikiText-2 (small)
- Training time: 1-2 hours
- Perplexity: ~25-30 (baseline)
- Can generate coherent short text

### WikiText-103 (medium)
- Training time: 6-12 hours
- Perplexity: ~20-25
- Better text generation

### OpenWebText (large)
- Training time: Days
- Perplexity: ~15-20
- High-quality text generation

## Next Steps

1. Create `config_gpt.py` with initial configuration
2. Implement `src/model_gpt.py` with decoder-only architecture
3. Create `src/dataset_lm.py` for WikiText-2
4. Implement `train_gpt.py` with perplexity evaluation
5. Create `generate_gpt.py` for text generation
6. Train and evaluate
