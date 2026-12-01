import os
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors


def build_tokenizer(texts, vocab_size, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>", "<sos>", "<eos>"],
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.decoder = decoders.ByteLevel()

    pad_id = tokenizer.token_to_id("<pad>")
    sos_id = tokenizer.token_to_id("<sos>")
    eos_id = tokenizer.token_to_id("<eos>")

    tokenizer.post_processor = processors.TemplateProcessing(
        single="<sos> $A <eos>",
        pair="<sos> $A <eos>:1 <sos> $B:1 <eos>:1",
        special_tokens=[
            ("<sos>", sos_id),
            ("<eos>", eos_id),
        ],
    )

    tokenizer.save(str(save_path))
    return tokenizer


def load_tokenizer(path):
    return Tokenizer.from_file(str(path))


def get_tokenizer_paths(tokenizer_dir, src_lang, tgt_lang):
    base = Path(tokenizer_dir)
    return base / f"tokenizer_{src_lang}.json", base / f"tokenizer_{tgt_lang}.json"
