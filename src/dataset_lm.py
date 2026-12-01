import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from pathlib import Path
import config_gpt as config
from src.tokenizer_utils import load_tokenizer, build_tokenizer


def load_or_train_tokenizer(tokenizer_dir, vocab_size, max_train_samples, max_seq_len):
    """Load or train BPE tokenizer for language modeling"""
    tokenizer_path = tokenizer_dir / "tokenizer.json"
    
    if tokenizer_path.exists():
        return load_tokenizer(str(tokenizer_path))
    
    # Load dataset for tokenizer training
    raw_dataset = load_dataset(
        config.DATASET_NAME,
        config.DATASET_CONFIG,
        split="train",
    )
    
    # Sample texts for tokenizer training
    sample = raw_dataset.select(range(min(max_train_samples or 10000, len(raw_dataset))))
    texts = [example["text"] for example in sample]
    
    # Build tokenizer
    tokenizer = build_tokenizer(texts, vocab_size, str(tokenizer_path))
    tokenizer.enable_truncation(max_seq_len)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    tokenizer.save(str(tokenizer_path))
    
    return tokenizer


class LanguageModelingDataset(Dataset):
    """Dataset for language modeling (next token prediction)"""
    def __init__(self, dataset, tokenizer, max_seq_len):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.pad_id = tokenizer.token_to_id("<pad>")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        text = self.dataset[idx]["text"]
        
        # Encode text
        ids = self.tokenizer.encode(text).ids
        
        # Add EOS token if not present
        eos_id = self.tokenizer.token_to_id("<eos>")
        if ids[-1] != eos_id:
            ids.append(eos_id)
        
        # Truncate or pad to max_seq_len
        if len(ids) > self.max_seq_len:
            ids = ids[:self.max_seq_len]
        else:
            ids = ids + [self.pad_id] * (self.max_seq_len - len(ids))
        
        # For language modeling, input and target are shifted
        # Input: tokens 0 to n-1
        # Target: tokens 1 to n
        input_ids = torch.tensor(ids[:-1], dtype=torch.long)
        target_ids = torch.tensor(ids[1:], dtype=torch.long)
        
        return input_ids, target_ids


def load_datasets(tokenizer_dir, vocab_size, max_seq_len, max_train_samples, max_val_samples):
    """Load training and validation datasets for language modeling"""
    tokenizer_dir = Path(tokenizer_dir)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    
    # Load or train tokenizer
    tokenizer = load_or_train_tokenizer(tokenizer_dir, vocab_size, max_train_samples, max_seq_len)
    
    # Load datasets
    raw_train = load_dataset(
        config.DATASET_NAME,
        config.DATASET_CONFIG,
        split="train",
    )
    raw_val = load_dataset(
        config.DATASET_NAME,
        config.DATASET_CONFIG,
        split="validation",
    )
    
    # Subsample if specified
    if max_train_samples is not None:
        raw_train = raw_train.select(range(min(max_train_samples, len(raw_train))))
    if max_val_samples is not None:
        raw_val = raw_val.select(range(min(max_val_samples, len(raw_val))))
    
    # Create datasets
    train_dataset = LanguageModelingDataset(raw_train, tokenizer, max_seq_len)
    val_dataset = LanguageModelingDataset(raw_val, tokenizer, max_seq_len)
    
    return train_dataset, val_dataset, tokenizer
