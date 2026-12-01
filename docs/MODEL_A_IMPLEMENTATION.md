# Model A: Direct Market-State Implementation

## Overview

Model A implements the direct market-state representation as specified in the BTC Market State AB Comparison Blueprint. It contains **31 causal features** computed from OHLCV data only, with no oscillation features.

## Components

### 1. Feature Engineering (`src/features/market_state.py`)

**MarketStateFeatures** class computes 31 causal features:

#### Returns (8 features)
- `log_return_1`, `log_return_5`, `log_return_15`, `log_return_60` - Multi-horizon log returns
- `signed_return_1`, `signed_return_5`, `signed_return_15`, `signed_return_60` - Direction indicators

#### Candle Geometry (5 features)
- `body_ratio` - Body size relative to prior close
- `range_ratio` - High-low range relative to prior close
- `upper_wick_ratio` - Upper wick relative to range
- `lower_wick_ratio` - Lower wick relative to range
- `close_location` - Close position within range (0-1)

#### Volume State (4 features)
- `log_volume` - Log1p of volume
- `volume_change` - Percentage change in volume
- `volume_zscore` - Robust z-score using rolling median/MAD
- `volume_rank` - Percentile rank in rolling window

#### Momentum/Trend (5 features)
- `momentum_short` - Sum of returns over short window (10)
- `momentum_long` - Sum of returns over long window (50)
- `sma_distance` - Distance from SMA
- `ema_spread` - Difference between short and long EMA
- `trend_slope` - Linear regression slope over window

#### Volatility/Range (4 features)
- `realized_variance` - Sum of squared returns over window
- `realized_volatility` - Sqrt of realized variance
- `atr` - Average True Range
- `range_atr_ratio` - Current range relative to ATR

#### Conventional Oscillators (3 features)
- `rsi` - Relative Strength Index (period 14)
- `bb_position` - Position within Bollinger Bands (0-1)
- `bb_width` - Band width relative to price

#### Quality/Missingness (2 features)
- `has_nan` - Whether any feature is NaN
- `gap_count` - Number of time gaps in recent history

**Total: 31 features**

### 2. Dataset (`src/datasets/market_state_dataset.py`)

**MarketStateDataset** class implements:

- **Causal data loading** from SQLite database
- **Target generation** for multiple horizons:
  - `target_return_{H}` - Log return H minutes ahead
  - `target_direction_{H}` - -1/0/1 for down/neutral/up
  - `target_volatility_{H}` - Realized volatility over H minutes
- **Walk-forward splits** with purging/embargo to prevent leakage
- **Valid sample filtering** - removes rows with NaN features or targets

### 3. Test Script (`test_model_a.py`)

Demonstrates the full pipeline:
1. Feature engineering
2. Dataset creation
3. Sample inspection
4. Batch loading with DataLoader
5. Feature statistics

## Database

Uses unified BTC database at:
```
C:\Users\Public\Documents\BTCData\btc_unified.db
```

**Schema:**
- Table: `btc_price_data`
- Columns: id, timestamp, datetime, open, high, low, close, volume, interval, source
- 352,324 rows of 1-minute OHLCV data
- Timestamps in milliseconds (UTC)

## Usage Example

```python
from src.features.market_state import MarketStateFeatures
from src.datasets.market_state_dataset import MarketStateDataset

# Load and compute features
feature_engine = MarketStateFeatures(lookback=512)
df = feature_engine.load_data(db_path)
df = feature_engine.compute_all_features(df)

# Create dataset
dataset = MarketStateDataset(
    db_path=db_path,
    lookback=512,
    target_horizons=[5, 15, 60],
    split='train',
)

# Get a sample
sample = dataset[0]
# sample['features'].shape = (512, 31)
# sample['target_return'].shape = (3,)
# sample['target_direction'].shape = (3,)
# sample['target_volatility'].shape = (3,)
```

## Key Design Principles

1. **Causality**: All features computed from past data only
2. **No oscillation features**: Model A strictly excludes phase, frequency, amplitude, etc.
3. **Reproducibility**: Feature definitions fixed before testing
4. **Leakage prevention**: Purging/embargo at split boundaries
5. **Missingness handling**: Explicit NaN masks and quality flags

## Test Results

Running `test_model_a.py`:
- Loaded 491 rows (20 days of data)
- Computed 31 features
- Created 244 valid samples (after warm-up)
- Features shape: (128, 31) per sample
- Targets: 3 horizons (5m, 15m, 60m)
- No NaN or Inf in features

## Next Steps

To complete the A/B comparison, you need to:

1. **Model B Implementation**: Add oscillation features (phase, frequency, amplitude, uncertainty)
2. **Transformer Model**: Implement the modern causal Transformer (GQA, RoPE, RMSNorm, SwiGLU)
3. **Training Pipeline**: Train both models with identical architecture and hyperparameters
4. **Evaluation**: Walk-forward evaluation with paired statistical comparison
5. **Ablations**: Test phase-only, period-only, null controls

## Files Created

- `src/features/market_state.py` - Feature engineering (449 lines)
- `src/datasets/market_state_dataset.py` - Dataset class (345 lines)
- `test_model_a.py` - Test script (104 lines)
- `MODEL_A_IMPLEMENTATION.md` - This documentation
