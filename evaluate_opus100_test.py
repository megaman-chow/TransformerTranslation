"""One-time held-out OPUS-100 English-to-French checkpoint evaluation."""

import torch
from datasets import load_dataset
from sacrebleu.metrics import BLEU, CHRF
from torch.utils.data import DataLoader

import config_improved as config
from src.dataset_improved import TranslationDataset, collate_translation_batch
from src.model_scratch import TransformerScratch
from src.tokenizer_utils import get_tokenizer_paths, load_tokenizer


def main():
    src_path, tgt_path = get_tokenizer_paths(
        config.TOKENIZER_DIR, config.SRC_LANG, config.TGT_LANG
    )
    src_tok, tgt_tok = load_tokenizer(src_path), load_tokenizer(tgt_path)
    src_tok.no_truncation()
    tgt_tok.no_truncation()

    test_raw = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG, split="test")
    test_data = TranslationDataset(
        test_raw, src_tok, tgt_tok, config.SRC_LANG, config.TGT_LANG, config.MAX_SEQ_LEN
    )
    loader = DataLoader(
        test_data,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=config.DEVICE.type == "cuda",
        collate_fn=collate_translation_batch,
    )

    path = f"{config.CHECKPOINT_DIR}/best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model_cfg = checkpoint.get("config", {})
    if model_cfg.get("architecture") != "pre_norm_sdpa_tied_embeddings_v1":
        raise ValueError("Checkpoint is not the expected from-scratch v3 architecture.")
    model = TransformerScratch(
        src_vocab_size=src_tok.get_vocab_size(),
        tgt_vocab_size=tgt_tok.get_vocab_size(),
        d_model=config.D_MODEL,
        num_heads=config.NUM_HEADS,
        num_encoder_layers=config.NUM_ENCODER_LAYERS,
        num_decoder_layers=config.NUM_DECODER_LAYERS,
        d_ff=config.D_FF,
        max_len=config.MAX_SEQ_LEN,
        dropout=config.DROPOUT,
    ).to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions, references = [], []
    examples = []
    with torch.inference_mode():
        for src, tgt in loader:
            src_device = src.to(config.DEVICE)
            with torch.autocast(
                device_type=config.DEVICE.type,
                dtype=torch.bfloat16,
                enabled=config.DEVICE.type == "cuda" and config.USE_BF16,
            ):
                decoded = model.greedy_decode(
                    src_device,
                    tgt_tok.token_to_id("<sos>"),
                    tgt_tok.token_to_id("<eos>"),
                    max_len=config.MAX_SEQ_LEN,
                )
            for src_ids, tgt_ids, pred_ids in zip(src, tgt, decoded):
                source = src_tok.decode(src_ids.tolist(), skip_special_tokens=True)
                reference = tgt_tok.decode(tgt_ids.tolist(), skip_special_tokens=True)
                prediction = tgt_tok.decode(pred_ids.tolist(), skip_special_tokens=True)
                references.append(reference)
                predictions.append(prediction)
                if len(examples) < 12:
                    examples.append((source, reference, prediction))

    print(f"Checkpoint: {path}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch')}")
    print(f"Validation loss: {checkpoint.get('val_loss'):.4f}")
    print(f"Validation BLEU: {checkpoint.get('bleu'):.2f}")
    print(f"Test examples: {len(test_data)}")
    print(f"Test BLEU: {BLEU().corpus_score(predictions, [references])}")
    print(f"Test chrF: {CHRF().corpus_score(predictions, [references])}")
    for i, (source, reference, prediction) in enumerate(examples, 1):
        print(f"\n[{i}] EN: {source}\nREF: {reference}\nFR : {prediction}")


if __name__ == "__main__":
    main()
