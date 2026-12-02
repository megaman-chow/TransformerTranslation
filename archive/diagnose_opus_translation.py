"""Inspect real reference and greedy-decoded pairs from the OPUS-100 split."""

import argparse

import torch
from datasets import load_dataset

import config_improved as config
from src.dataset_improved import TranslationDataset
from src.model import Transformer
from src.model_scratch import TransformerScratch
from src.tokenizer_utils import get_tokenizer_paths, load_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--max-decode-len", type=int, default=64)
    parser.add_argument("--greedy", action="store_true", help="Use slow autoregressive generation")
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("--count must be positive")

    src_path, tgt_path = get_tokenizer_paths(
        config.TOKENIZER_DIR, config.SRC_LANG, config.TGT_LANG
    )
    src_tok, tgt_tok = load_tokenizer(src_path), load_tokenizer(tgt_path)
    src_tok.no_truncation()
    tgt_tok.no_truncation()
    raw = load_dataset(
        config.DATASET_NAME, config.DATASET_CONFIG, split=args.split
    )
    count = min(args.count, len(raw))
    data = raw.select(range(count))
    dataset = TranslationDataset(
        data, src_tok, tgt_tok, config.SRC_LANG, config.TGT_LANG, config.MAX_SEQ_LEN
    )
    batch = [dataset[i] for i in range(count)]
    from src.dataset_improved import collate_translation_batch

    src, tgt = collate_translation_batch(batch)
    checkpoint_path = config.CHECKPOINT_DIR + "/best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=True)
    model_class = (
        TransformerScratch
        if checkpoint.get("config", {}).get("architecture")
        == "pre_norm_sdpa_tied_embeddings_v1"
        else Transformer
    )
    model = model_class(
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

    with torch.inference_mode():
        src_device, tgt_device = src.to(config.DEVICE), tgt.to(config.DEVICE)
        if args.greedy:
            predictions = model.greedy_decode(
                src_device,
                tgt_tok.token_to_id("<sos>"),
                tgt_tok.token_to_id("<eos>"),
                max_len=min(config.MAX_SEQ_LEN, args.max_decode_len),
            )
            token_accuracy = None
        else:
            logits = model(src_device, tgt_device)
            predictions = torch.cat(
                [tgt_device[:, :1], logits.argmax(dim=-1)], dim=1
            )
            gold = tgt_device[:, 1:]
            mask = gold != tgt_tok.token_to_id("<pad>")
            token_accuracy = ((predictions[:, 1:] == gold) & mask).sum().item() / mask.sum().item()

    print(f"Split={args.split}; checkpoint epoch={checkpoint.get('epoch')}; BLEU={checkpoint.get('bleu')}")
    if token_accuracy is not None:
        print(f"Teacher-forced token accuracy on this sample: {token_accuracy:.3%}")
    for index, (src_ids, tgt_ids, pred_ids) in enumerate(zip(src, tgt, predictions), start=1):
        print(f"\n[{index}]")
        print("EN :", src_tok.decode(src_ids.tolist(), skip_special_tokens=True))
        print("REF:", tgt_tok.decode(tgt_ids.tolist(), skip_special_tokens=True))
        label = "GREEDY" if args.greedy else "TEACHER-FORCED"
        print(f"{label}:", tgt_tok.decode(pred_ids.tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
