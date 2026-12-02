import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SRC_LANG = "en"
TGT_LANG = "fr"
# Use smaller dataset for fast training
DATASET_NAME = "ShinnosukeU/opus-en-fr-small"
DATASET_CONFIG = "default"
MAX_TRAIN_SAMPLES = 100_000  # More than original, but manageable
MAX_VAL_SAMPLES = 5_000

TOKENIZER_DIR = "tokenizers_fast"
VOCAB_SIZE = 32_000
MAX_SEQ_LEN = 256

# Keep improved model architecture
D_MODEL = 384
NUM_HEADS = 8
NUM_ENCODER_LAYERS = 4
NUM_DECODER_LAYERS = 4
D_FF = 1536
DROPOUT = 0.1

# Smaller batch size for speed
BATCH_SIZE = 16
LEARNING_RATE = 5e-4
NUM_EPOCHS = 15
WARMUP_STEPS = 2000
LABEL_SMOOTHING = 0.1
GRAD_CLIP = 1.0

CHECKPOINT_DIR = "checkpoints_fast"
SAVE_EVERY = 2
