import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SRC_LANG = "en"
TGT_LANG = "fr"
DATASET_NAME = "ShinnosukeU/opus-en-fr-small"
DATASET_CONFIG = "default"
MAX_TRAIN_SAMPLES = 50_000
MAX_VAL_SAMPLES = 3_000

TOKENIZER_DIR = "tokenizers_opus_v2"
VOCAB_SIZE = 16_000
MAX_SEQ_LEN = 128

D_MODEL = 256
NUM_HEADS = 8
NUM_ENCODER_LAYERS = 3
NUM_DECODER_LAYERS = 3
D_FF = 1024
DROPOUT = 0.1

BATCH_SIZE = 16 if DEVICE.type == "cuda" else 4
LEARNING_RATE = 1e-4
NUM_EPOCHS = 10
WARMUP_STEPS = 500
LABEL_SMOOTHING = 0.1
GRAD_CLIP = 1.0

CHECKPOINT_DIR = "checkpoints_opus_v2"
SAVE_EVERY = 1
SEED = 42
