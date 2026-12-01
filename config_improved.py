import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SRC_LANG = "en"
TGT_LANG = "fr"
# Use larger OPUS dataset with more diverse content
DATASET_NAME = "Helsinki-NLP/opus-100"
DATASET_CONFIG = "en-fr"
MAX_TRAIN_SAMPLES = 100_000
MAX_VAL_SAMPLES = 2_000     # OPUS-100's official validation split has 2,000 pairs

TOKENIZER_DIR = "tokenizers_opus100_scratch_v3"
VOCAB_SIZE = 16_000         # Suited to fitting token statistics from a 100K-pair scratch run
MAX_SEQ_LEN = 192

# Scale up model architecture
D_MODEL = 384               # Increase from 256 (balanced for speed)
NUM_HEADS = 8
NUM_ENCODER_LAYERS = 4      # Increase from 3
NUM_DECODER_LAYERS = 4      # Increase from 3
D_FF = 1536                 # Increase from 1024
DROPOUT = 0.1

BATCH_SIZE = 16 if DEVICE.type == "cuda" else 4
LEARNING_RATE = 3e-4
NUM_EPOCHS = 30
WARMUP_STEPS = 2_000
LABEL_SMOOTHING = 0.05
GRAD_CLIP = 1.0

CHECKPOINT_DIR = "checkpoints_opus100_scratch_v3"
USE_BF16 = True
SEED = 42
