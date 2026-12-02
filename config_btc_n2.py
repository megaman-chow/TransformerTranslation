"""BTC market-state Transformer ablation config (surrogate).

Run:  $env:BTC_CONFIG="config_btc_n2"; python train_btc.py
See docs/BTC_Market_State_AB_Comparison_Blueprint.txt section 13.
"""

from config_btc_b import *  # noqa: F401,F403  (inherits all hyperparams)

OSCILLATION_MODE = "surrogate"
CHECKPOINT_DIR = "checkpoints_btc_n2"
LOG_NAME = "training_btc_n2.log"
