"""Configuration for the BTC market-state Transformer (Model A)."""

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data
DB_PATH = r"C:/Users/Public/Documents/BTCData/btc_unified.db"
LOOKBACK = 512                 # candles of context per sample
TARGET_HORIZONS = [5, 15, 60]  # minutes ahead
N_FEATURES = 95                # 60 market + 5 osc scales x 7 stats
PURGE_EMBARGO = 60             # rows (= minutes) trimmed at split boundaries
# Higher-timeframe bars (minutes) for causal multi-timeframe features;
# empty tuple disables them. Adds 8 features per timeframe.
MTF_TIMEFRAMES = (5, 15, 60)
# Causal regime/symbolic-state channels (vol/trend/direction/momentum
# regimes); adds 5 features. See src/features/regime_state.py.
REGIME_STATE = True

# Oscillation feature slots (A/B blueprint section 02/09).
# 'none' reserves neutral zero slots (Model A / A0 baseline);
# 'real' feeds causal oscillation estimates (Model B / B1).
OSCILLATION_MODE = "real"
OSC_SCALES = (15, 30, 60, 120, 240)
OSC_SNR_THRESHOLD = 2.5

# Chronological split fractions (train / val / test)
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15                # test gets the remainder

# Model ("medium" tier from docs/MODEL_A_COMPLETE.md)
D_MODEL = 384
N_LAYERS = 8
N_QUERY_HEADS = 8
N_KV_HEADS = 4
D_FF = 1536
MAX_SEQ_LEN = 512
ROPE_BASE = 10000
DROPOUT = 0.1

# Training
BATCH_SIZE = 128 if DEVICE.type == "cuda" else 16
LEARNING_RATE = 3e-4
WARMUP_STEPS = 1_000
NUM_EPOCHS = 30
LABEL_SMOOTHING = 0.0
GRAD_CLIP = 1.0
EARLY_STOP_PATIENCE = 5
WEIGHT_DECAY = 0.01

# Loss weights and target scales.
# return/volatility targets are tiny (~1e-4); scaling keeps losses O(1).
LAMBDA_RETURN = 1.0
LAMBDA_DIRECTION = 1.0
LAMBDA_VOLATILITY = 0.5
LAMBDA_QUANTILE = 1.0
RETURN_SCALE = 1e4             # log-return -> basis points
VOLATILITY_SCALE = 1e4

# Return-distribution head (blueprint section 15 "Distribution" target;
# pinball loss is the primary A/B metric per section 12).
N_QUANTILES = 5
QUANTILE_LEVELS = [0.1, 0.25, 0.5, 0.75, 0.9]

CHECKPOINT_DIR = "checkpoints_btc_b"
LOG_NAME = "training_btc_b.log"
SEED = 42
