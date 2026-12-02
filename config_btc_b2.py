"""BTC market-state Transformer ablation config (phase).

Run:  $env:BTC_CONFIG="config_btc_b2"; python train_btc.py
See docs/BTC_Market_State_AB_Comparison_Blueprint.txt section 13.
"""

from config_btc_b import *  # noqa: F401,F403  (inherits all hyperparams)

OSCILLATION_MODE = "phase"
CHECKPOINT_DIR = "checkpoints_btc_b2"
LOG_NAME = "training_btc_b2.log"
