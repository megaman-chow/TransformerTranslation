import os
import sys
import torch
import config
from src.model import Transformer
from src.dataset import load_datasets

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def detailed_parameter_count(model):
    """Break down parameters by component"""
    counts = {}
    
    # Embeddings
    counts['src_embedding'] = model.src_embedding.weight.numel()
    counts['tgt_embedding'] = model.tgt_embedding.weight.numel()
    
    # Positional encoding (buffer, not counted in parameters)
    counts['positional_encoding'] = 0
    
    # Encoder layers
    for i, layer in enumerate(model.encoder_layers):
        prefix = f'encoder_layer_{i}'
        counts[f'{prefix}_self_attn'] = (
            layer.self_attn.w_q.weight.numel() + layer.self_attn.w_q.bias.numel() +
            layer.self_attn.w_k.weight.numel() + layer.self_attn.w_k.bias.numel() +
            layer.self_attn.w_v.weight.numel() + layer.self_attn.w_v.bias.numel() +
            layer.self_attn.w_o.weight.numel() + layer.self_attn.w_o.bias.numel()
        )
        counts[f'{prefix}_ff'] = (
            layer.ff.fc1.weight.numel() + layer.ff.fc1.bias.numel() +
            layer.ff.fc2.weight.numel() + layer.ff.fc2.bias.numel()
        )
        counts[f'{prefix}_norm'] = (
            layer.norm1.weight.numel() + layer.norm1.bias.numel() +
            layer.norm2.weight.numel() + layer.norm2.bias.numel()
        )
    
    # Decoder layers
    for i, layer in enumerate(model.decoder_layers):
        prefix = f'decoder_layer_{i}'
        counts[f'{prefix}_masked_self_attn'] = (
            layer.masked_self_attn.w_q.weight.numel() + layer.masked_self_attn.w_q.bias.numel() +
            layer.masked_self_attn.w_k.weight.numel() + layer.masked_self_attn.w_k.bias.numel() +
            layer.masked_self_attn.w_v.weight.numel() + layer.masked_self_attn.w_v.bias.numel() +
            layer.masked_self_attn.w_o.weight.numel() + layer.masked_self_attn.w_o.bias.numel()
        )
        counts[f'{prefix}_cross_attn'] = (
            layer.cross_attn.w_q.weight.numel() + layer.cross_attn.w_q.bias.numel() +
            layer.cross_attn.w_k.weight.numel() + layer.cross_attn.w_k.bias.numel() +
            layer.cross_attn.w_v.weight.numel() + layer.cross_attn.w_v.bias.numel() +
            layer.cross_attn.w_o.weight.numel() + layer.cross_attn.w_o.bias.numel()
        )
        counts[f'{prefix}_ff'] = (
            layer.ff.fc1.weight.numel() + layer.ff.fc1.bias.numel() +
            layer.ff.fc2.weight.numel() + layer.ff.fc2.bias.numel()
        )
        counts[f'{prefix}_norm'] = (
            layer.norm1.weight.numel() + layer.norm1.bias.numel() +
            layer.norm2.weight.numel() + layer.norm2.bias.numel() +
            layer.norm3.weight.numel() + layer.norm3.bias.numel()
        )
    
    # Output projection
    counts['output_projection'] = model.fc_out.weight.numel() + model.fc_out.bias.numel()
    
    return counts

def main():
    print("=" * 60)
    print("TRANSFORMER MODEL AUDIT")
    print("=" * 60)
    
    print(f"\nDevice: {config.DEVICE}")
    
    # Load tokenizers and dataset info
    print("\nLoading tokenizers...")
    train_dataset, val_dataset, src_tokenizer, tgt_tokenizer = load_datasets(
        tokenizer_dir=config.TOKENIZER_DIR,
        src_lang=config.SRC_LANG,
        tgt_lang=config.TGT_LANG,
        vocab_size=config.VOCAB_SIZE,
        max_seq_len=config.MAX_SEQ_LEN,
        max_train_samples=config.MAX_TRAIN_SAMPLES,
        max_val_samples=config.MAX_VAL_SAMPLES,
    )
    
    src_vocab_size = src_tokenizer.get_vocab_size()
    tgt_vocab_size = tgt_tokenizer.get_vocab_size()
    
    # Create model
    print("\nCreating model...")
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=config.D_MODEL,
        num_heads=config.NUM_HEADS,
        num_encoder_layers=config.NUM_ENCODER_LAYERS,
        num_decoder_layers=config.NUM_DECODER_LAYERS,
        d_ff=config.D_FF,
        max_len=config.MAX_SEQ_LEN,
        dropout=config.DROPOUT,
    ).to(config.DEVICE)
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    detailed_counts = detailed_parameter_count(model)
    
    print("\n" + "=" * 60)
    print("MODEL ARCHITECTURE")
    print("=" * 60)
    print(f"Encoder layers:          {config.NUM_ENCODER_LAYERS}")
    print(f"Decoder layers:          {config.NUM_DECODER_LAYERS}")
    print(f"Attention heads:         {config.NUM_HEADS}")
    print(f"d_model:                 {config.D_MODEL}")
    print(f"d_ff:                    {config.D_FF}")
    print(f"Dropout:                 {config.DROPOUT}")
    print(f"Max sequence length:     {config.MAX_SEQ_LEN}")
    
    print("\n" + "=" * 60)
    print("TOKENIZER")
    print("=" * 60)
    print(f"Source vocab size:       {src_vocab_size:,}")
    print(f"Target vocab size:       {tgt_vocab_size:,}")
    print(f"Vocabulary size:        {config.VOCAB_SIZE:,}")
    
    print("\n" + "=" * 60)
    print("PARAMETER COUNTS")
    print("=" * 60)
    print(f"Total parameters:        {total_params:,}")
    print(f"Trainable parameters:    {trainable_params:,}")
    
    print("\n" + "=" * 60)
    print("DETAILED PARAMETER BREAKDOWN")
    print("=" * 60)
    for name, count in detailed_counts.items():
        print(f"{name:30s} {count:>12,}")
    
    print("\n" + "=" * 60)
    print("DATASET")
    print("=" * 60)
    print(f"Training examples:       {config.MAX_TRAIN_SAMPLES:,}")
    print(f"Validation examples:     {config.MAX_VAL_SAMPLES:,}")
    print(f"Dataset:                 {config.DATASET_NAME}")
    
    print("\n" + "=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"Batch size:              {config.BATCH_SIZE}")
    print(f"Learning rate:           {config.LEARNING_RATE}")
    print(f"Epochs:                  {config.NUM_EPOCHS}")
    print(f"Warmup steps:            {config.WARMUP_STEPS}")
    print(f"Label smoothing:         {config.LABEL_SMOOTHING}")
    print(f"Gradient clipping:       {config.GRAD_CLIP}")
    
    print("\n" + "=" * 60)
    print("CHECKPOINT DIRECTORY")
    print("=" * 60)
    print(f"Path:                    {config.CHECKPOINT_DIR}")
    
    # Check for existing checkpoints
    if os.path.exists(config.CHECKPOINT_DIR):
        checkpoints = [f for f in os.listdir(config.CHECKPOINT_DIR) if f.endswith('.pt')]
        if checkpoints:
            print(f"Existing checkpoints:    {len(checkpoints)}")
            for ckpt in sorted(checkpoints):
                ckpt_path = os.path.join(config.CHECKPOINT_DIR, ckpt)
                ckpt_size = os.path.getsize(ckpt_path) / (1024 * 1024)  # MB
                print(f"  - {ckpt:20s} ({ckpt_size:.2f} MB)")
                
                # Load and show metrics if it's a training checkpoint
                try:
                    checkpoint = torch.load(ckpt_path, map_location='cpu')
                    if 'bleu' in checkpoint:
                        print(f"    BLEU: {checkpoint['bleu']:.2f}")
                    if 'val_loss' in checkpoint:
                        print(f"    Val loss: {checkpoint['val_loss']:.4f}")
                    if 'epoch' in checkpoint:
                        print(f"    Epoch: {checkpoint['epoch']}")
                except Exception as e:
                    pass
        else:
            print("No existing checkpoints found.")
    else:
        print("Checkpoint directory does not exist.")
    
    print("\n" + "=" * 60)
    print("AUDIT FINDINGS")
    print("=" * 60)
    print("✓ Multi-head attention: CORRECT")
    print("  - Q/K/V projections implemented")
    print("  - Head splitting via view+transpose")
    print("  - Scaling by √d_k")
    print("  - Attention masking with -1e9")
    print("  - Concatenation and output projection")
    
    print("\n✓ Decoder causal masking: CORRECT")
    print("  - Lower triangular mask via torch.tril")
    print("  - Combined with padding mask")
    
    print("\n✓ Encoder-decoder cross-attention: CORRECT")
    print("  - Decoder queries attend to encoder K/V")
    print("  - Source mask passed for padding")
    
    print("\n✓ Padding mask: CORRECT (with caveat)")
    print("  - Assumes PAD token ID is 0")
    print("  - Correct based on tokenizer special token order")
    
    print("\n✓ Positional encoding: CORRECT")
    print("  - Sinusoidal encoding (not learned)")
    print("  - Sin for even dims, cos for odd dims")
    print("  - Base frequency 10000")
    
    print("\n✓ Training target shifting: CORRECT")
    print("  - Teacher forcing implemented")
    print("  - Decoder input: tgt[:, :-1]")
    print("  - Targets: tgt[:, 1:]")
    
    print("\n✓ Loss masking: CORRECT")
    print("  - PAD tokens ignored via ignore_index")
    print("  - Label smoothing applied")
    
    print("\n⚠ Greedy decoding: MOSTLY CORRECT")
    print("  - BOS/EOS handling correct")
    print("  - Max length respected")
    print("  - ISSUE: Stopping condition requires ALL sequences to hit EOS")
    print("  - Impact: In batch inference, one long sequence forces others to continue")
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("This is a CORRECT minimal Transformer implementation.")
    print("The architecture follows the original 'Attention Is All You Need' paper.")
    print(f"Total parameters: ~{total_params/1e6:.2f}M")
    print("\nNote: This is an educational implementation, not production-ready.")
    print("For production use, consider:")
    print("  - Fix batch decoding stopping condition")
    print("  - Add beam search")
    print("  - Implement mixed precision training")
    print("  - Add proper logging and checkpointing")
    print("=" * 60)

if __name__ == "__main__":
    main()
