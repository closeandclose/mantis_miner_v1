#!/usr/bin/env python3
"""
Technical Indicators Calculator from OHLCV Data

Calculates comprehensive technical indicators from Open, High, Low, Close, Volume data.
Can be used to enhance LSTM models with additional features.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional


def calculate_technical_indicators(
    open_prices: np.ndarray,
    high_prices: np.ndarray,
    low_prices: np.ndarray,
    close_prices: np.ndarray,
    volumes: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, list]:
    """
    Calculate comprehensive technical indicators from OHLCV data.
    
    Args:
        open_prices: Array of open prices
        high_prices: Array of high prices
        low_prices: Array of low prices
        close_prices: Array of close prices
        volumes: Optional array of volumes (can be None)
    
    Returns:
        Tuple of:
        - indicators: NumPy array of shape (len(prices), n_features) with all indicators
        - feature_names: List of feature names for reference
    """
    # Convert to pandas DataFrame for easier calculations
    df = pd.DataFrame({
        'open': open_prices,
        'high': high_prices,
        'low': low_prices,
        'close': close_prices,
        'volume': volumes if volumes is not None else np.zeros(len(close_prices))
    })
    
    # ============================================
    # 1. MOVING AVERAGES (Price-based)
    # ============================================
    
    # Simple Moving Averages
    df['sma_20'] = df['close'].rolling(window=20, min_periods=1).mean()
    df['sma_50'] = df['close'].rolling(window=50, min_periods=1).mean()
    df['sma_100'] = df['close'].rolling(window=100, min_periods=1).mean()
    
    # Exponential Moving Averages
    df['ema_12'] = df['close'].ewm(span=12, adjust=False, min_periods=1).mean()
    df['ema_26'] = df['close'].ewm(span=26, adjust=False, min_periods=1).mean()
    df['ema_50'] = df['close'].ewm(span=50, adjust=False, min_periods=1).mean()
    
    # Price position relative to moving averages
    df['price_sma20_ratio'] = df['close'] / (df['sma_20'] + 1e-10)
    df['price_sma50_ratio'] = df['close'] / (df['sma_50'] + 1e-10)
    
    # ============================================
    # 2. RSI (Relative Strength Index)
    # ============================================
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / (loss + 1e-10)  # Add small epsilon to avoid division by zero
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # ============================================
    # 3. MACD (Moving Average Convergence Divergence)
    # ============================================
    df['macd'] = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False, min_periods=1).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # ============================================
    # 4. BOLLINGER BANDS
    # ============================================
    df['bb_middle'] = df['close'].rolling(window=20, min_periods=1).mean()
    bb_std = df['close'].rolling(window=20, min_periods=1).std()
    df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
    df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / (df['bb_middle'] + 1e-10)
    df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)  # 0-1 scale
    
    # ============================================
    # 5. PRICE CHANGES & RETURNS
    # ============================================
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / (df['close'].shift(1) + 1e-10))
    
    # ============================================
    # 6. VOLATILITY
    # ============================================
    df['volatility'] = df['returns'].rolling(window=20, min_periods=1).std()
    df['volatility_long'] = df['returns'].rolling(window=50, min_periods=1).std()
    
    # ============================================
    # 7. PRICE RANGES (using High-Low)
    # ============================================
    df['hl_range'] = df['high'] - df['low']
    df['hl_range_pct'] = df['hl_range'] / (df['close'] + 1e-10)
    
    # True Range (for ATR calculation)
    df['tr1'] = df['high'] - df['low']
    df['tr2'] = abs(df['high'] - df['close'].shift(1))
    df['tr3'] = abs(df['low'] - df['close'].shift(1))
    df['true_range'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
    df['atr'] = df['true_range'].rolling(window=14, min_periods=1).mean()
    df['atr_pct'] = df['atr'] / (df['close'] + 1e-10)
    
    # ============================================
    # 8. MOMENTUM INDICATORS
    # ============================================
    # Rate of Change
    df['roc'] = df['close'].pct_change(periods=10) * 100
    
    # Stochastic Oscillator
    low_14 = df['low'].rolling(window=14, min_periods=1).min()
    high_14 = df['high'].rolling(window=14, min_periods=1).max()
    df['stoch_k'] = 100 * ((df['close'] - low_14) / (high_14 - low_14 + 1e-10))
    df['stoch_d'] = df['stoch_k'].rolling(window=3, min_periods=1).mean()
    
    # ============================================
    # 9. VOLUME INDICATORS (if volume available)
    # ============================================
    if volumes is not None and np.any(volumes > 0):
        df['volume_sma'] = df['volume'].rolling(window=20, min_periods=1).mean()
        df['volume_ratio'] = df['volume'] / (df['volume_sma'] + 1e-10)
        
        # On-Balance Volume (OBV)
        df['obv'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
        df['obv_ema'] = df['obv'].ewm(span=20, adjust=False, min_periods=1).mean()
        
        # Volume Price Trend (VPT)
        df['vpt'] = (df['close'].pct_change() * df['volume']).fillna(0).cumsum()
        
        # Price-Volume Trend
        df['pvt'] = ((df['close'] - df['close'].shift(1)) / df['close'].shift(1) * df['volume']).fillna(0).cumsum()
    else:
        # Fill with zeros if no volume data
        df['volume_sma'] = 0.0
        df['volume_ratio'] = 0.0
        df['obv'] = 0.0
        df['obv_ema'] = 0.0
        df['vpt'] = 0.0
        df['pvt'] = 0.0
    
    # ============================================
    # 10. ADDITIONAL PRICE FEATURES
    # ============================================
    # Body size (Open-Close difference)
    df['body_size'] = abs(df['close'] - df['open'])
    df['body_size_pct'] = df['body_size'] / (df['close'] + 1e-10)
    
    # Upper and lower wicks
    df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
    df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
    df['wick_ratio'] = df['upper_wick'] / (df['lower_wick'] + 1e-10)
    
    # ============================================
    # 11. TREND INDICATORS
    # ============================================
    # ADX components (simplified)
    plus_dm = np.where(
        (df['high'].diff() > df['low'].diff().abs()) & (df['high'].diff() > 0),
        df['high'].diff(),
        0
    )
    minus_dm = np.where(
        (df['low'].diff().abs() > df['high'].diff()) & (df['low'].diff() < 0),
        df['low'].diff().abs(),
        0
    )
    df['plus_di'] = 100 * (pd.Series(plus_dm).rolling(14, min_periods=1).mean() / (df['atr'] + 1e-10))
    df['minus_di'] = 100 * (pd.Series(minus_dm).rolling(14, min_periods=1).mean() / (df['atr'] + 1e-10))
    df['dx'] = 100 * abs(df['plus_di'] - df['minus_di']) / (df['plus_di'] + df['minus_di'] + 1e-10)
    df['adx'] = df['dx'].rolling(window=14, min_periods=1).mean()
    
    # ============================================
    # SELECT AND PREPARE INDICATORS
    # ============================================
    
    # Select all indicator columns (exclude raw OHLCV)
    indicator_cols = [
        # Moving Averages
        'sma_20', 'sma_50', 'sma_100',
        'ema_12', 'ema_26', 'ema_50',
        'price_sma20_ratio', 'price_sma50_ratio',
        
        # Momentum
        'rsi', 'roc', 'stoch_k', 'stoch_d',
        
        # MACD
        'macd', 'macd_signal', 'macd_hist',
        
        # Bollinger Bands
        'bb_width', 'bb_position',
        
        # Volatility
        'volatility', 'volatility_long',
        'atr', 'atr_pct',
        
        # Price Ranges
        'hl_range_pct',
        
        # Volume (if available)
        'volume_ratio', 'obv_ema', 'vpt',
        
        # Price Features
        'body_size_pct', 'wick_ratio',
        
        # Trend
        'adx', 'plus_di', 'minus_di',
    ]
    
    # Extract indicators
    indicators_df = df[indicator_cols].copy()
    
    # Fill NaN values: forward fill first, then backward fill, then zero
    # Use ffill/bfill methods (compatible with both old and new pandas)
    try:
        indicators_df = indicators_df.fillna(method='ffill').fillna(method='bfill').fillna(0)
    except TypeError:
        # New pandas version uses different syntax
        indicators_df = indicators_df.ffill().bfill().fillna(0)
    
    # Replace infinite values with 0
    indicators_df = indicators_df.replace([np.inf, -np.inf], 0)
    
    # Convert to numpy array
    indicators = indicators_df.values.astype(np.float32)
    
    return indicators, indicator_cols


def add_technical_indicators_to_klines(
    klines: list,
    use_volume: bool = True
) -> Tuple[np.ndarray, list]:
    """
    Extract OHLCV from klines and calculate technical indicators.
    
    Args:
        klines: List of klines where each kline is:
            - Binance format: [timestamp, open, high, low, close, volume, ...]
            - EODHD format: [timestamp, open, high, low, close, volume]
        use_volume: Whether to use volume data (set False if volume is unreliable)
    
    Returns:
        Tuple of:
        - indicators: NumPy array of shape (len(klines), n_features)
        - feature_names: List of feature names
    """
    # Extract OHLCV from klines
    # Binance: [timestamp, open, high, low, close, volume, ...]
    # EODHD: [timestamp, open, high, low, close, volume]
    open_prices = np.array([kline[1] for kline in klines], dtype=np.float32)
    high_prices = np.array([kline[2] for kline in klines], dtype=np.float32)
    low_prices = np.array([kline[3] for kline in klines], dtype=np.float32)
    close_prices = np.array([kline[4] for kline in klines], dtype=np.float32)
    
    if use_volume and len(klines[0]) > 5:
        volumes = np.array([kline[5] for kline in klines], dtype=np.float32)
    else:
        volumes = None
    
    return calculate_technical_indicators(
        open_prices, high_prices, low_prices, close_prices, volumes
    )


# Example usage
if __name__ == "__main__":
    # Example: Create sample OHLCV data
    np.random.seed(42)
    n = 1000
    prices = 100 + np.cumsum(np.random.randn(n) * 0.5)
    
    # Simulate OHLCV
    close_prices = prices
    open_prices = np.roll(close_prices, 1)
    high_prices = close_prices + np.abs(np.random.randn(n) * 0.3)
    low_prices = close_prices - np.abs(np.random.randn(n) * 0.3)
    volumes = np.random.randint(1000, 10000, n)
    
    # Calculate indicators
    indicators, feature_names = calculate_technical_indicators(
        open_prices, high_prices, low_prices, close_prices, volumes
    )
    
    print(f"✅ Calculated {len(feature_names)} technical indicators")
    print(f"   Shape: {indicators.shape}")
    print(f"\nFeatures:")
    for i, name in enumerate(feature_names):
        print(f"  {i+1:2d}. {name}")
    
    print(f"\nSample values (first 5 rows, first 5 features):")
    print(indicators[:5, :5])

