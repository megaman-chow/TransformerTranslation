import os
import sys
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
import sacrebleu

sys.path.insert(0, os.path.dirname(__file__))

import config
from src.model import Transformer
from src.dataset import collate_translation_batch, load_datasets


def create_model(src_vocab_size, tgt_vocab_size):
    return Transformer(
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
    warmup_steps = max(1, config.WARMUP_STEPS)
    return config.LEARNING_RATE * min(1.0, step / warmup_steps)


def compute_loss(logits, targets, pad_id):
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_id,
        label_smoothing=config.LABEL_SMOOTHING,
    )
    return loss


@torch.no_grad()
def evaluate(model, dataloader, src_tokenizer, tgt_tokenizer):
    model.eval()
    pad_id = tgt_tokenizer.token_to_id("<pad>")
    total_loss = 0.0
    total_samples = 0
    references = []
    predictions = []
    sos_id = tgt_tokenizer.token_to_id("<sos>")
    eos_id = tgt_tokenizer.token_to_id("<eos>")

    for src, tgt in tqdm(dataloader, desc="Evaluating"):
        src = src.to(config.DEVICE)
        tgt = tgt.to(config.DEVICE)
        logits = model(src, tgt)
        targets = tgt[:, 1:]
        loss = compute_loss(logits, targets, pad_id)
        total_loss += loss.item() * src.size(0)
        total_samples += src.size(0)

        decoded = model.greedy_decode(src, sos_id, eos_id, max_len=config.MAX_SEQ_LEN)
        for pred_ids in decoded:
            text = tgt_tokenizer.decode(pred_ids.tolist(), skip_special_tokens=True)
            predictions.append(text)
        for tgt_ids in tgt:
            text = tgt_tokenizer.decode(tgt_ids.tolist(), skip_special_tokens=True)
            references.append(text)

    if total_samples == 0:
        raise ValueError("Validation dataset is empty; check MAX_VAL_SAMPLES and dataset split.")
    avg_loss = total_loss / total_samples
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    return avg_loss, bleu.score


def train_epoch(model, dataloader, optimizer, pad_id, step):
    model.train()
    total_loss = 0.0
    total_samples = 0
    progress = tqdm(dataloader, desc="Training")
    for src, tgt in progress:
        src = src.to(config.DEVICE)
        tgt = tgt.to(config.DEVICE)

        step[0] += 1
        lr = get_lr(step[0])
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        logits = model(src, tgt)
        targets = tgt[:, 1:]
        loss = compute_loss(logits, targets, pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item() * src.size(0)
        total_samples += src.size(0)
        progress.set_postfix({"loss": loss.item(), "lr": lr})
    return total_loss / total_samples


def main():
    seed = getattr(config, "SEED", 42)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Using device: {config.DEVICE}")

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

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=config.DEVICE.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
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
    optimizer = build_optimizer(model)

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    step = [0]

    best_bleu = -1.0
    for epoch in range(1, config.NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.NUM_EPOCHS}")
        train_loss = train_epoch(model, train_loader, optimizer, tgt_tokenizer.token_to_id("<pad>"), step)
        print(f"Train loss: {train_loss:.4f}")

        val_loss, bleu = evaluate(model, val_loader, src_tokenizer, tgt_tokenizer)
        print(f"Val loss: {val_loss:.4f} | BLEU: {bleu:.2f}")

        if bleu > best_bleu:
            best_bleu = bleu
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "bleu": bleu,
                    "val_loss": val_loss,
                    "seed": seed,
                    "config": {
                        "dataset": config.DATASET_NAME,
                        "src_lang": config.SRC_LANG,
                        "tgt_lang": config.TGT_LANG,
                        "vocab_size": config.VOCAB_SIZE,
                        "max_seq_len": config.MAX_SEQ_LEN,
                        "d_model": config.D_MODEL,
                        "num_heads": config.NUM_HEADS,
                        "num_encoder_layers": config.NUM_ENCODER_LAYERS,
                        "num_decoder_layers": config.NUM_DECODER_LAYERS,
                        "d_ff": config.D_FF,
                    },
                },
                os.path.join(config.CHECKPOINT_DIR, "best.pt"),
            )
            print("Saved new best checkpoint.")

        if epoch % config.SAVE_EVERY == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "bleu": bleu,
                    "val_loss": val_loss,
                    "seed": seed,
                },
                os.path.join(config.CHECKPOINT_DIR, f"epoch_{epoch}.pt"),
            )


if __name__ == "__main__":
    main()
