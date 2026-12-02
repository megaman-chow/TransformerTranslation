import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SRC_LANG = "en"
TGT_LANG = "fr"
DATASET_NAME = "Helsinki-NLP/opus-100"
DATASET_CONFIG = "en-fr"
MAX_TRAIN_SAMPLES = 1_000_000  # full OPUS-100 en-fr train split
MAX_VAL_SAMPLES = 2_000       # OPUS-100's official validation split has 2,000 pairs

TOKENIZER_DIR = "tokenizers_xl"
VOCAB_SIZE = 32_000
MAX_SEQ_LEN = 192

# Same architecture as config_big (~77M params with the larger vocab)
D_MODEL = 512
NUM_HEADS = 8
NUM_ENCODER_LAYERS = 6
NUM_DECODER_LAYERS = 6
D_FF = 2048
DROPOUT = 0.1

BATCH_SIZE = 32 if DEVICE.type == "cuda" else 4
LEARNING_RATE = 3e-4
NUM_EPOCHS = 16
WARMUP_STEPS = 4_000
LABEL_SMOOTHING = 0.05
GRAD_CLIP = 1.0
EARLY_STOP_PATIENCE = 3       # stop after this many epochs without val-loss improvement

CHECKPOINT_DIR = "checkpoints_xl"
USE_BF16 = True
SEED = 42
