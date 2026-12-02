import os
import sys
import torch

sys.path.insert(0, os.path.dirname(__file__))

import config_big as config
from src.model import Transformer
from src.model_scratch import TransformerScratch
from src.tokenizer_utils import load_tokenizer, get_tokenizer_paths


def load_model(src_tokenizer, tgt_tokenizer, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=True)
    model_class = (
        TransformerScratch
        if checkpoint.get("config", {}).get("architecture")
        == "pre_norm_sdpa_tied_embeddings_v1"
        else Transformer
    )
    model = model_class(
        src_vocab_size=src_tokenizer.get_vocab_size(),
        tgt_vocab_size=tgt_tokenizer.get_vocab_size(),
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
    return model


def translate_sentence(model, src_tokenizer, tgt_tokenizer, sentence,
                       beam_width=1, length_penalty=0.7):
    encoded = src_tokenizer.encode(sentence)
    src_ids = encoded.ids
    pad_id = src_tokenizer.token_to_id("<pad>")
    eos_id = src_tokenizer.token_to_id("<eos>")
    if pad_id != 0 or eos_id is None:
        raise ValueError("Source tokenizer is missing the expected special tokens.")
    if len(src_ids) > config.MAX_SEQ_LEN:
        src_ids = src_ids[: config.MAX_SEQ_LEN - 1] + [eos_id]
    while len(src_ids) < config.MAX_SEQ_LEN:
        src_ids.append(pad_id)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=config.DEVICE)

    sos_id = tgt_tokenizer.token_to_id("<sos>")
    eos_id = tgt_tokenizer.token_to_id("<eos>")
    if beam_width > 1:
        src_tensor = src_tensor[:1]
        output = model.beam_decode(
            src_tensor, sos_id, eos_id,
            beam_width=beam_width, max_len=config.MAX_SEQ_LEN,
            length_penalty=length_penalty,
        )
    else:
        output = model.greedy_decode(src_tensor, sos_id, eos_id, max_len=config.MAX_SEQ_LEN)
    return tgt_tokenizer.decode(output[0].tolist(), skip_special_tokens=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join(config.CHECKPOINT_DIR, "best.pt"))
    parser.add_argument("--sentence", default="Hello, how are you?")
    parser.add_argument("--beam", type=int, default=4, help="Beam width (1 = greedy)")
    parser.add_argument("--alpha", type=float, default=0.7, help="Length penalty")
    args = parser.parse_args()

    src_path, tgt_path = get_tokenizer_paths(config.TOKENIZER_DIR, config.SRC_LANG, config.TGT_LANG)
    src_tokenizer = load_tokenizer(src_path)
    tgt_tokenizer = load_tokenizer(tgt_path)
    src_tokenizer.no_truncation()
    tgt_tokenizer.no_truncation()
    model = load_model(src_tokenizer, tgt_tokenizer, args.checkpoint)

    translation = translate_sentence(
        model, src_tokenizer, tgt_tokenizer, args.sentence,
        beam_width=args.beam, length_penalty=args.alpha,
    )
    print(f"EN: {args.sentence}")
    print(f"FR: {translation}")


if __name__ == "__main__":
    main()
