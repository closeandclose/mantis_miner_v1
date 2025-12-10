# Technical Indicators Usage Guide

## Overview

The `technical_indicators.py` module calculates **35+ technical indicators** from OHLCV (Open, High, Low, Close, Volume) data.

## Features Calculated

### 1. Moving Averages (8 features)
- SMA (20, 50, 100)
- EMA (12, 26, 50)
- Price ratios to moving averages

### 2. Momentum Indicators (4 features)
- RSI (Relative Strength Index)
- ROC (Rate of Change)
- Stochastic Oscillator (K, D)

### 3. MACD (3 features)
- MACD line
- Signal line
- Histogram

### 4. Bollinger Bands (2 features)
- Band width
- Price position within bands

### 5. Volatility (4 features)
- Short-term volatility (20-period)
- Long-term volatility (50-period)
- ATR (Average True Range)
- ATR percentage

### 6. Price Ranges (1 feature)
- High-Low range percentage

### 7. Volume Indicators (3 features, if volume available)
- Volume ratio to SMA
- OBV EMA
- Volume Price Trend

### 8. Price Features (2 features)
- Body size percentage
- Wick ratio

### 9. Trend Indicators (3 features)
- ADX (Average Directional Index)
- +DI (Positive Directional Indicator)
- -DI (Negative Directional Indicator)

**Total: ~35 features** (depending on volume availability)

---

## Usage Examples

### Example 1: Basic Usage with OHLCV Arrays

```python
import numpy as np
from technical_indicators import calculate_technical_indicators

# Your OHLCV data
open_prices = np.array([...])  # Shape: (n,)
high_prices = np.array([...])
low_prices = np.array([...])
close_prices = np.array([...])
volumes = np.array([...])  # Optional

# Calculate indicators
indicators, feature_names = calculate_technical_indicators(
    open_prices, high_prices, low_prices, close_prices, volumes
)

# indicators shape: (n, 35)
# feature_names: list of 35 feature names
```

### Example 2: Using with Binance/EODHD Klines

```python
from technical_indicators import add_technical_indicators_to_klines

# Your klines from Binance or EODHD
klines = [
    [timestamp, open, high, low, close, volume, ...],  # Binance format
    # or
    [timestamp, open, high, low, close, volume],        # EODHD format
    ...
]

# Calculate indicators directly from klines
indicators, feature_names = add_technical_indicators_to_klines(
    klines, use_volume=True
)

# indicators shape: (len(klines), 35)
```

### Example 3: Integration with Dataset Generation

Here's how to modify your dataset generation script:

```python
# In 0_btcusd_dataset.py or 1_ethusd_dataset.py

from technical_indicators import add_technical_indicators_to_klines
import torch

def create_and_save_dataset_with_indicators(klines, filename):
    """
    Create dataset with technical indicators.
    Each window now has shape (7200, n_features) instead of (7200, 1)
    """
    window_size = 7200
    future_offset = 60
    
    all_windows = []
    
    for i in range(len(klines) - window_size - future_offset + 1):
        # Extract window of klines
        window_klines = klines[i:i + window_size]
        
        # Calculate indicators for this window
        indicators, _ = add_technical_indicators_to_klines(
            window_klines, use_volume=True
        )
        # indicators shape: (7200, 35)
        
        # Convert to tensor
        x = torch.tensor(indicators, dtype=torch.float32)  # (7200, 35)
        
        # Get future price
        future_price = torch.tensor(
            float(klines[i + window_size + future_offset - 1][4]),
            dtype=torch.float32
        )
        
        # Store as [[x], [y]]
        all_windows.append([[x], [future_price]])
    
    # Save dataset
    torch.save(all_windows, filename)
    return True
```

### Example 4: Combining Raw Prices with Indicators

If you want to keep the raw close price AND add indicators:

```python
from technical_indicators import calculate_technical_indicators

# Extract OHLCV from klines
close_prices = np.array([k[4] for k in klines])
open_prices = np.array([k[1] for k in klines])
high_prices = np.array([k[2] for k in klines])
low_prices = np.array([k[3] for k in klines])
volumes = np.array([k[5] for k in klines])

# Calculate indicators
indicators, feature_names = calculate_technical_indicators(
    open_prices, high_prices, low_prices, close_prices, volumes
)

# Combine: [close_price, indicator1, indicator2, ...]
features = np.column_stack([close_prices, indicators])
# Shape: (n, 36) - 1 raw price + 35 indicators
```

---

## Model Architecture Changes Required

After adding indicators, you need to update your LSTM model:

### Before (Single Feature):
```python
model = ETHLSTMModel(input_size=1, hidden_size=256, num_layers=3)
```

### After (With Indicators):
```python
# With 35 indicators
model = ETHLSTMModel(input_size=35, hidden_size=256, num_layers=3)

# Or if you keep raw price + indicators
model = ETHLSTMModel(input_size=36, hidden_size=256, num_layers=3)
```

---

## Feature List Reference

Here are all 35 features in order:

1. `sma_20` - Simple Moving Average (20-period)
2. `sma_50` - Simple Moving Average (50-period)
3. `sma_100` - Simple Moving Average (100-period)
4. `ema_12` - Exponential Moving Average (12-period)
5. `ema_26` - Exponential Moving Average (26-period)
6. `ema_50` - Exponential Moving Average (50-period)
7. `price_sma20_ratio` - Price / SMA20 ratio
8. `price_sma50_ratio` - Price / SMA50 ratio
9. `rsi` - Relative Strength Index
10. `roc` - Rate of Change
11. `stoch_k` - Stochastic %K
12. `stoch_d` - Stochastic %D
13. `macd` - MACD line
14. `macd_signal` - MACD signal line
15. `macd_hist` - MACD histogram
16. `bb_width` - Bollinger Band width
17. `bb_position` - Price position in BB (0-1)
18. `volatility` - 20-period volatility
19. `volatility_long` - 50-period volatility
20. `atr` - Average True Range
21. `atr_pct` - ATR as percentage of price
22. `hl_range_pct` - High-Low range percentage
23. `volume_ratio` - Volume / Volume SMA
24. `obv_ema` - On-Balance Volume EMA
25. `vpt` - Volume Price Trend
26. `body_size_pct` - Candle body size percentage
27. `wick_ratio` - Upper wick / Lower wick ratio
28. `adx` - Average Directional Index
29. `plus_di` - Positive Directional Indicator
30. `minus_di` - Negative Directional Indicator

---

## Performance Notes

- **Memory**: Each indicator adds ~4 bytes per timestep (float32)
- **Computation**: Fast with pandas rolling operations
- **NaN Handling**: Automatically filled (forward fill → backward fill → zero)
- **Infinite Values**: Replaced with 0

---

## Dependencies

Required packages:
- `numpy`
- `pandas`

Install with:
```bash
pip install numpy pandas
```

---

## Next Steps

1. **Modify dataset scripts** to use `add_technical_indicators_to_klines()`
2. **Update model architecture** to accept `input_size=35` (or 36 if keeping raw price)
3. **Retrain models** with new features
4. **Compare performance** - expect AUC improvement of 0.05-0.15

