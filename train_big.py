import os
import sys
import random
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
import sacrebleu

sys.path.insert(0, os.path.dirname(__file__))

import config_big as config
from src.model_scratch import TransformerScratch
from src.dataset_improved import collate_translation_batch, load_datasets
from src.telegram_notifier import notify_training_event


def safe_notify(message):
    """Telegram is best-effort; a notification failure must never stop training."""
    try:
        notify_training_event(message)
    except Exception as exc:
        print(f"Telegram notification skipped ({type(exc).__name__}).")


def create_model(src_vocab_size, tgt_vocab_size):
    return TransformerScratch(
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


def build_optimizer(model):
    return AdamW(model.parameters(), lr=config.LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)


def get_lr(step):
    return config.LEARNING_RATE * min(1.0, step / max(1, config.WARMUP_STEPS))


def compute_loss(logits, targets, pad_id):
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_id,
        label_smoothing=config.LABEL_SMOOTHING,
    )
    return loss


@torch.no_grad()
def evaluate_loss(model, dataloader, tgt_tokenizer):
    model.eval()
    pad_id = tgt_tokenizer.token_to_id("<pad>")
    total_loss = 0.0
    total_samples = 0

    for src, tgt in tqdm(dataloader, desc="Validation loss"):
        src = src.to(config.DEVICE)
        tgt = tgt.to(config.DEVICE)
        with torch.autocast(
            device_type=config.DEVICE.type,
            dtype=torch.bfloat16,
            enabled=config.DEVICE.type == "cuda" and getattr(config, "USE_BF16", True),
        ):
            logits = model(src, tgt)
            targets = tgt[:, 1:]
            loss = compute_loss(logits, targets, pad_id)
        total_loss += loss.item() * src.size(0)
        total_samples += src.size(0)

    if total_samples == 0:
        raise ValueError("Validation dataset is empty; check the OPUS-100 validation split.")
    return total_loss / total_samples


@torch.no_grad()
def evaluate_bleu(model, dataloader, src_tokenizer, tgt_tokenizer):
    model.eval()
    references = []
    predictions = []
    sos_id = tgt_tokenizer.token_to_id("<sos>")
    eos_id = tgt_tokenizer.token_to_id("<eos>")
    for src, tgt in tqdm(dataloader, desc="Final BLEU"):
        src = src.to(config.DEVICE)
        with torch.autocast(
            device_type=config.DEVICE.type,
            dtype=torch.bfloat16,
            enabled=config.DEVICE.type == "cuda" and getattr(config, "USE_BF16", True),
        ):
            decoded = model.greedy_decode(src, sos_id, eos_id, max_len=config.MAX_SEQ_LEN)
        for pred_ids in decoded:
            predictions.append(tgt_tokenizer.decode(pred_ids.tolist(), skip_special_tokens=True))
        for tgt_ids in tgt:
            references.append(tgt_tokenizer.decode(tgt_ids.tolist(), skip_special_tokens=True))
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    return bleu.score


def train_epoch(model, dataloader, optimizer, pad_id, step, progress_callback=None):
    model.train()
    total_loss = 0.0
    total_samples = 0
    progress = tqdm(dataloader, desc="Training")
    total_batches = len(dataloader)
    next_progress_percent = 20
    for batch_index, (src, tgt) in enumerate(progress, start=1):
        src = src.to(config.DEVICE)
        tgt = tgt.to(config.DEVICE)

        step[0] += 1
        lr = get_lr(step[0])
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=config.DEVICE.type,
            dtype=torch.bfloat16,
            enabled=config.DEVICE.type == "cuda" and getattr(config, "USE_BF16", True),
        ):
            logits = model(src, tgt)
            targets = tgt[:, 1:]
            loss = compute_loss(logits, targets, pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item() * src.size(0)
        total_samples += src.size(0)
        progress.set_postfix({"loss": loss.item(), "lr": lr})
        percent = batch_index * 100 // total_batches
        if progress_callback and percent >= next_progress_percent:
            progress_callback(next_progress_percent, loss.item(), step[0])
            next_progress_percent += 20
    return total_loss / total_samples


def main():
    seed = getattr(config, "SEED", 42)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Using device: {config.DEVICE}")
    print(f"Improved Configuration:")
    print(f"  Dataset: {config.DATASET_NAME}")
    print(f"  Training samples: {config.MAX_TRAIN_SAMPLES:,}")
    print(f"  Model: d_model={config.D_MODEL}, layers={config.NUM_ENCODER_LAYERS}/{config.NUM_DECODER_LAYERS}")
    print(f"  Parameters: Will be calculated after model creation")

    train_dataset, val_dataset, src_tokenizer, tgt_tokenizer = load_datasets(
        tokenizer_dir=config.TOKENIZER_DIR,
        src_lang=config.SRC_LANG,
        tgt_lang=config.TGT_LANG,
        vocab_size=config.VOCAB_SIZE,
        max_seq_len=config.MAX_SEQ_LEN,
        max_train_samples=config.MAX_TRAIN_SAMPLES,
        max_val_samples=config.MAX_VAL_SAMPLES,
    )

    print(f"Source vocab size: {src_tokenizer.get_vocab_size()}")
    print(f"Target vocab size: {tgt_tokenizer.get_vocab_size()}")

    train_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=config.DEVICE.type == "cuda",
        generator=train_generator,
        collate_fn=collate_translation_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=config.DEVICE.type == "cuda",
        collate_fn=collate_translation_batch,
    )

    model = create_model(src_tokenizer.get_vocab_size(), tgt_tokenizer.get_vocab_size())
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    
    optimizer = build_optimizer(model)

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    
    # Resume from the latest completed epoch and select checkpoints by validation loss.
    start_epoch = 1
    best_val_loss = float("inf")
    step = [0]
    best_path = os.path.join(config.CHECKPOINT_DIR, "best.pt")
    latest_path = os.path.join(config.CHECKPOINT_DIR, "latest.pt")
    
    if os.path.exists(best_path):
        best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
        best_val_loss = best_checkpoint.get("val_loss", float("inf"))

    if os.path.exists(latest_path):
        print(f"Auto-resuming from checkpoint: {latest_path}")
        checkpoint = torch.load(latest_path, map_location=config.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        step[0] = checkpoint.get("step", 0)
        if checkpoint.get("train_loader_generator_state") is not None:
            train_generator.set_state(checkpoint["train_loader_generator_state"].cpu())
        if checkpoint.get("torch_rng_state") is not None:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in checkpoint["cuda_rng_state_all"]]
            )
        print(f"Resuming at epoch {start_epoch}, best validation loss: {best_val_loss:.4f}")
    else:
        print("Starting training from scratch")

    if start_epoch > config.NUM_EPOCHS:
        print("Training is already complete for the configured epoch count.")
        checkpoint = torch.load(best_path, map_location=config.DEVICE, weights_only=True)
        if checkpoint.get("bleu") is None:
            model.load_state_dict(checkpoint["model_state_dict"])
            bleu = evaluate_bleu(model, val_loader, src_tokenizer, tgt_tokenizer)
            checkpoint["bleu"] = bleu
            torch.save(checkpoint, best_path)
            print(f"Completed pending validation BLEU: {bleu:.2f}")
            safe_notify(
                f"Translation training finished its pending validation. "
                f"Best checkpoint: epoch {checkpoint['epoch']}, "
                f"validation loss {checkpoint['val_loss']:.4f}, BLEU {bleu:.2f}."
            )
        return

    safe_notify(
        f"Translation training started or resumed at epoch {start_epoch}/"
        f"{config.NUM_EPOCHS}. Dataset {config.DATASET_NAME}/{config.DATASET_CONFIG}; "
        f"device {config.DEVICE}."
    )

    patience = getattr(config, "EARLY_STOP_PATIENCE", 0)
    epochs_without_improvement = 0

    for epoch in range(start_epoch, config.NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.NUM_EPOCHS}")
        epoch_started = time.time()
        safe_notify(f"Translation training: epoch {epoch}/{config.NUM_EPOCHS} started.")
        def report_progress(percent, batch_loss, global_step):
            safe_notify(
                f"Translation training: epoch {epoch}/{config.NUM_EPOCHS} "
                f"reached {percent}% (global step {global_step}); "
                f"latest batch loss {batch_loss:.4f}."
            )

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            tgt_tokenizer.token_to_id("<pad>"),
            step,
            progress_callback=report_progress,
        )
        print(f"Train loss: {train_loss:.4f}")

        val_loss = evaluate_loss(model, val_loader, tgt_tokenizer)
        print(f"Val loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "step": step[0],
                    "model_state_dict": model.state_dict(),
                    "bleu": None,
                    "val_loss": val_loss,
                    "seed": seed,
                    "config": {
                        "architecture": "pre_norm_sdpa_tied_embeddings_v1",
                        "dataset": config.DATASET_NAME,
                        "dataset_config": config.DATASET_CONFIG,
                        "vocab_size": config.VOCAB_SIZE,
                        "max_seq_len": config.MAX_SEQ_LEN,
                        "d_model": config.D_MODEL,
                        "num_heads": config.NUM_HEADS,
                        "num_encoder_layers": config.NUM_ENCODER_LAYERS,
                        "num_decoder_layers": config.NUM_DECODER_LAYERS,
                        "d_ff": config.D_FF,
                    },
                },
                best_path,
            )
            print("Saved new best validation-loss checkpoint.")
            safe_notify(
                f"Translation training: new best checkpoint at epoch {epoch}; "
                f"validation loss {val_loss:.4f}."
            )
        else:
            epochs_without_improvement += 1

        latest_checkpoint = {
            "epoch": epoch,
            "step": step[0],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "seed": seed,
            "config": {
                "architecture": "pre_norm_sdpa_tied_embeddings_v1",
                "dataset": config.DATASET_NAME,
                "dataset_config": config.DATASET_CONFIG,
                "vocab_size": config.VOCAB_SIZE,
                "max_seq_len": config.MAX_SEQ_LEN,
                "d_model": config.D_MODEL,
                "num_heads": config.NUM_HEADS,
                "num_encoder_layers": config.NUM_ENCODER_LAYERS,
                "num_decoder_layers": config.NUM_DECODER_LAYERS,
                "d_ff": config.D_FF,
            },
            "train_loader_generator_state": train_generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        torch.save(latest_checkpoint, latest_path)
        safe_notify(
            f"Translation training: epoch {epoch}/{config.NUM_EPOCHS} complete; "
            f"train loss {train_loss:.4f}, validation loss {val_loss:.4f}, "
            f"duration {(time.time() - epoch_started) / 60:.1f} min. "
            f"Resume checkpoint saved."
        )

        if patience and epochs_without_improvement >= patience:
            print(
                f"Early stopping: no validation-loss improvement for "
                f"{patience} epoch(s)."
            )
            safe_notify(
                f"Translation training: early stopping at epoch {epoch}; "
                f"no validation improvement for {patience} epochs."
            )
            break

    # Expensive autoregressive generation is run once, on the selected checkpoint.
    checkpoint = torch.load(best_path, map_location=config.DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    bleu = evaluate_bleu(model, val_loader, src_tokenizer, tgt_tokenizer)
    checkpoint["bleu"] = bleu
    torch.save(checkpoint, best_path)
    print(f"Best checkpoint validation loss: {checkpoint['val_loss']:.4f} | BLEU: {bleu:.2f}")
    safe_notify(
        f"Translation training complete: {config.NUM_EPOCHS} epochs. "
        f"Best checkpoint epoch {checkpoint['epoch']}; "
        f"validation loss {checkpoint['val_loss']:.4f}; BLEU {bleu:.2f}. "
        f"Checkpoint: {os.path.abspath(best_path)}"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        safe_notify(
            "Translation training interrupted. The latest completed-epoch "
            "checkpoint is saved and will resume on the next launch."
        )
        raise
    except Exception as exc:
        safe_notify(
            f"Translation training failed: {type(exc).__name__}: {str(exc)[:1200]}"
        )
        raise
