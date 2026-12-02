"""BTC market-state Transformer ablation config (quality).

Run:  $env:BTC_CONFIG="config_btc_b5"; python train_btc.py
See docs/BTC_Market_State_AB_Comparison_Blueprint.txt section 13.
"""

from config_btc_b import *  # noqa: F401,F403  (inherits all hyperparams)

OSCILLATION_MODE = "quality"
CHECKPOINT_DIR = "checkpoints_btc_b5"
LOG_NAME = "training_btc_b5.log"
