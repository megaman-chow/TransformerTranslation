import hashlib
import json
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from datasets import load_dataset
import config
from src.tokenizer_utils import load_tokenizer, build_tokenizer, get_tokenizer_paths


def load_or_train_tokenizers(
    tokenizer_dir, src_lang, tgt_lang, vocab_size, max_train_samples, max_seq_len,
    training_data=None,
):
    src_path, tgt_path = get_tokenizer_paths(tokenizer_dir, src_lang, tgt_lang)
    manifest_path = src_path.parent / "tokenizer_manifest.json"
    if training_data is None:
        raw_dataset = load_dataset(
            config.DATASET_NAME,
            config.DATASET_CONFIG,
            split="train",
        )
        training_data = raw_dataset.select(
            range(min(max_train_samples, len(raw_dataset)))
        )

    fingerprint = hashlib.sha256()
    fingerprint.update(config.DATASET_NAME.encode("utf-8"))
    fingerprint.update(src_lang.encode("utf-8"))
    fingerprint.update(tgt_lang.encode("utf-8"))
    fingerprint.update(str(vocab_size).encode("ascii"))
    for example in training_data:
        fingerprint.update(example[src_lang].encode("utf-8"))
        fingerprint.update(b"\0")
        fingerprint.update(example[tgt_lang].encode("utf-8"))
        fingerprint.update(b"\n")
    manifest = {
        "dataset": config.DATASET_NAME,
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "vocab_size": vocab_size,
        "max_seq_len": max_seq_len,
        "training_data_sha256": fingerprint.hexdigest(),
    }
    if src_path.exists() and tgt_path.exists() and manifest_path.exists():
        try:
            if json.loads(manifest_path.read_text(encoding="utf-8")) == manifest:
                return load_tokenizer(src_path), load_tokenizer(tgt_path)
        except (OSError, json.JSONDecodeError):
            pass

    src_texts = []
    tgt_texts = []
    for example in training_data:
        src_texts.append(example[src_lang])
        tgt_texts.append(example[tgt_lang])

    src_tokenizer = build_tokenizer(src_texts, vocab_size, src_path)
    tgt_tokenizer = build_tokenizer(tgt_texts, vocab_size, tgt_path)
    src_tokenizer.save(str(src_path))
    tgt_tokenizer.save(str(tgt_path))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return src_tokenizer, tgt_tokenizer


class TranslationDataset(Dataset):
    def __init__(self, dataset, src_tokenizer, tgt_tokenizer, src_lang, tgt_lang, max_seq_len):
        self.dataset = dataset
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.max_seq_len = max_seq_len
        self.src_pad_id = src_tokenizer.token_to_id("<pad>")
        self.tgt_pad_id = tgt_tokenizer.token_to_id("<pad>")
        self.src_eos_id = src_tokenizer.token_to_id("<eos>")
        self.tgt_eos_id = tgt_tokenizer.token_to_id("<eos>")
        if max_seq_len < 2:
            raise ValueError("max_seq_len must be at least 2 to retain SOS and EOS tokens.")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        src_ids = self.src_tokenizer.encode(example[self.src_lang]).ids
        tgt_ids = self.tgt_tokenizer.encode(example[self.tgt_lang]).ids
        src_ids = self._truncate(src_ids, self.src_eos_id)
        tgt_ids = self._truncate(tgt_ids, self.tgt_eos_id)
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)

    def _truncate(self, ids, eos_id):
        if len(ids) > self.max_seq_len:
            # Preserve EOS so the model still learns where truncated sentences end.
            ids = ids[: self.max_seq_len - 1] + [eos_id]
        return ids


def collate_translation_batch(batch):
    """Pad only to each batch's longest source and target sequences."""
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
        config.DATASET_NAME,
        config.DATASET_CONFIG,
        split="train",
    )
    if len(raw_train) < 2:
        raise ValueError("The training split must contain at least two examples.")

    # Reserve a reproducible holdout from train for checkpoint selection. The
    # official test split remains untouched by training and model selection.
    train_count = min(max_train_samples, len(raw_train) - 1)
    val_count = min(max_val_samples, len(raw_train) - train_count)
    if val_count < 1:
        raise ValueError("At least one validation example is required.")
    split = raw_train.train_test_split(
        train_size=train_count,
        test_size=val_count,
        seed=42,
        shuffle=True,
    )
    train_data = split["train"]
    val_data = split["test"]

    src_tokenizer, tgt_tokenizer = load_or_train_tokenizers(
        tokenizer_dir, src_lang, tgt_lang, vocab_size, max_train_samples,
        max_seq_len, training_data=train_data,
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
