"""Dataset helpers for the broader OPUS-100 English--French corpus."""

import hashlib
import json
from pathlib import Path

import torch
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

import config_improved as config
from src.tokenizer_utils import build_tokenizer, get_tokenizer_paths, load_tokenizer


def _text(example, language):
    """Support OPUS-100's nested schema and simple language-keyed datasets."""
    translations = example.get("translation")
    if translations is not None:
        return translations[language]
    return example[language]


def load_or_train_tokenizers(
    tokenizer_dir,
    src_lang,
    tgt_lang,
    vocab_size,
    max_train_samples,
    max_seq_len,
    training_data=None,
):
    src_path, tgt_path = get_tokenizer_paths(tokenizer_dir, src_lang, tgt_lang)
    manifest_path = src_path.parent / "tokenizer_manifest.json"

    if training_data is None:
        raw_train = load_dataset(
            config.DATASET_NAME, config.DATASET_CONFIG, split="train"
        )
        training_data = raw_train.select(
            range(min(max_train_samples, len(raw_train)))
        )

    digest = hashlib.sha256()
    digest.update(config.DATASET_NAME.encode("utf-8"))
    digest.update(config.DATASET_CONFIG.encode("utf-8"))
    digest.update(f"{src_lang}:{tgt_lang}:{vocab_size}".encode("utf-8"))
    for example in training_data:
        digest.update(_text(example, src_lang).encode("utf-8"))
        digest.update(b"\0")
        digest.update(_text(example, tgt_lang).encode("utf-8"))
        digest.update(b"\n")

    manifest = {
        "dataset": config.DATASET_NAME,
        "config": config.DATASET_CONFIG,
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "vocab_size": vocab_size,
        "max_seq_len": max_seq_len,
        "training_data_sha256": digest.hexdigest(),
    }
    if src_path.exists() and tgt_path.exists() and manifest_path.exists():
        try:
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
            if cached == manifest:
                return load_tokenizer(src_path), load_tokenizer(tgt_path)
        except (OSError, json.JSONDecodeError):
            pass

    src_texts = [_text(example, src_lang) for example in training_data]
    tgt_texts = [_text(example, tgt_lang) for example in training_data]
    src_tokenizer = build_tokenizer(src_texts, vocab_size, src_path)
    tgt_tokenizer = build_tokenizer(tgt_texts, vocab_size, tgt_path)
    src_tokenizer.save(str(src_path))
    tgt_tokenizer.save(str(tgt_path))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return src_tokenizer, tgt_tokenizer


class TranslationDataset(Dataset):
    def __init__(self, dataset, src_tokenizer, tgt_tokenizer, src_lang, tgt_lang, max_seq_len):
        if max_seq_len < 2:
            raise ValueError("max_seq_len must be at least 2 to retain SOS and EOS.")
        self.dataset = dataset
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.max_seq_len = max_seq_len
        self.src_eos_id = src_tokenizer.token_to_id("<eos>")
        self.tgt_eos_id = tgt_tokenizer.token_to_id("<eos>")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        src_ids = self.src_tokenizer.encode(_text(example, self.src_lang)).ids
        tgt_ids = self.tgt_tokenizer.encode(_text(example, self.tgt_lang)).ids
        return (
            torch.tensor(self._truncate(src_ids, self.src_eos_id), dtype=torch.long),
            torch.tensor(self._truncate(tgt_ids, self.tgt_eos_id), dtype=torch.long),
        )

    def _truncate(self, ids, eos_id):
        if len(ids) > self.max_seq_len:
            ids = ids[: self.max_seq_len - 1] + [eos_id]
        return ids


def collate_translation_batch(batch):
    sources, targets = zip(*batch)
    return (
        pad_sequence(sources, batch_first=True, padding_value=0),
        pad_sequence(targets, batch_first=True, padding_value=0),
    )


def load_datasets(
    tokenizer_dir,
    src_lang,
    tgt_lang,
    vocab_size,
    max_seq_len,
    max_train_samples,
    max_val_samples,
):
    raw_train = load_dataset(
        config.DATASET_NAME, config.DATASET_CONFIG, split="train"
    )
    raw_val = load_dataset(
        config.DATASET_NAME, config.DATASET_CONFIG, split="validation"
    )

    train_count = min(max_train_samples, len(raw_train))
    val_count = min(max_val_samples, len(raw_val))
    if train_count == 0 or val_count == 0:
        raise ValueError("OPUS-100 must provide nonempty train and validation splits.")

    # Draw examples across the complete corpus rather than taking only its head.
    train_data = raw_train.shuffle(seed=getattr(config, "SEED", 42)).select(
        range(train_count)
    )
    val_data = raw_val.select(range(val_count))

    src_tokenizer, tgt_tokenizer = load_or_train_tokenizers(
        tokenizer_dir,
        src_lang,
        tgt_lang,
        vocab_size,
        max_train_samples,
        max_seq_len,
        training_data=train_data,
    )
    for tokenizer in (src_tokenizer, tgt_tokenizer):
        tokenizer.no_truncation()
        tokenizer.no_padding()
        if tokenizer.token_to_id("<pad>") != 0:
            raise ValueError("Expected <pad> to have token ID 0 for model masking.")
        if tokenizer.token_to_id("<eos>") is None:
            raise ValueError("Tokenizer is missing the required <eos> token.")

    train_dataset = TranslationDataset(
        train_data, src_tokenizer, tgt_tokenizer, src_lang, tgt_lang, max_seq_len
    )
    val_dataset = TranslationDataset(
        val_data, src_tokenizer, tgt_tokenizer, src_lang, tgt_lang, max_seq_len
    )
    return train_dataset, val_dataset, src_tokenizer, tgt_tokenizer
