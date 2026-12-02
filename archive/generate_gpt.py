import os
import sys
import torch

sys.path.insert(0, os.path.dirname(__file__))

import config_gpt as config
from src.model_gpt import GPTModel
from src.tokenizer_utils import load_tokenizer
from pathlib import Path


def load_model(tokenizer, checkpoint_path):
    model = GPTModel(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=config.D_MODEL,
        num_heads=config.NUM_HEADS,
        num_layers=config.NUM_LAYERS,
        d_ff=config.D_FF,
        max_len=config.MAX_SEQ_LEN,
        dropout=config.DROPOUT,
    ).to(config.DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join(config.CHECKPOINT_DIR, "best.pt"))
    parser.add_argument("--prompt", default="The quick brown fox")
    parser.add_argument("--max_tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    args = parser.parse_args()

    # Load tokenizer
    tokenizer_path = Path(config.TOKENIZER_DIR) / "tokenizer.json"
    tokenizer = load_tokenizer(str(tokenizer_path))
    
    # Load model
    model = load_model(tokenizer, args.checkpoint)

    # Generate text
    generated = model.generate(
        prompt=args.prompt,
        tokenizer=tokenizer,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    
    print(f"Prompt: {args.prompt}")
    print(f"Generated: {generated}")


if __name__ == "__main__":
    main()
