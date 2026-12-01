import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Language modeling configuration
DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
MAX_TRAIN_SAMPLES = None  # Use full dataset
MAX_VAL_SAMPLES = None    # Use full dataset

TOKENIZER_DIR = "tokenizers_gpt"
VOCAB_SIZE = 32_000
MAX_SEQ_LEN = 256

# Decoder-only architecture
D_MODEL = 384
NUM_HEADS = 8
NUM_LAYERS = 8  # More layers since no encoder
D_FF = 1536
DROPOUT = 0.2  # Increased to reduce overfitting

BATCH_SIZE = 32 if DEVICE.type == "cuda" else 8
LEARNING_RATE = 3e-4  # Lower for better convergence
NUM_EPOCHS = 20  # Increased for better training
WARMUP_STEPS = 2000
GRAD_CLIP = 1.0

CHECKPOINT_DIR = "checkpoints_gpt_v2"
SAVE_EVERY = 2
