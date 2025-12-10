#!/usr/bin/env python3
"""
BTC Price Predictor
Predicts BTC price 1 hour later using the trained LSTM model.

Usage:
    python btc_predictor.py

Requirements:
    - Trained model: btcusd_dataset_lstm_model.pt
    - Internet connection for Binance API
"""

import torch
import torch.nn as nn
import numpy as np
import requests
from datetime import datetime, timedelta
from pathlib import Path
import logging
import sys
import argparse
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Model architecture (must match training)
class BTCLSTMModel(nn.Module):
    """
    LSTM model for BTC price prediction.
    Predicts 1-hour-ahead price from 7200-minute sequence.
    """
    
    def __init__(self, input_size: int = 1, hidden_size: int = 256, num_layers: int = 3, dropout: float = 0.3, bidirectional: bool = True):
        super(BTCLSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # Bidirectional LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,  # (batch, seq_len, features)
            bidirectional=bidirectional
        )
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.lstm_output_size, self.lstm_output_size)
        self.fc2 = nn.Linear(self.lstm_output_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc4 = nn.Linear(hidden_size // 2, 1)  # Output: single price value
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(self.lstm_output_size)
    
    def forward(self, x):
        """Forward pass."""
        num_directions = 2 if self.bidirectional else 1
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size, dtype=x.dtype, device=x.device)
        c0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size, dtype=x.dtype, device=x.device)
        
        lstm_out, (h_n, c_n) = self.lstm(x, (h0, c0))
        last_output = lstm_out[:, -1, :]  # (batch_size, lstm_output_size)
        
        out = self.layer_norm(last_output)
        out = self.dropout(out)
        out = torch.relu(self.fc1(out))
        out = self.dropout(out)
        out = torch.relu(self.fc2(out))
        out = self.dropout(out)
        out = torch.relu(self.fc3(out))
        out = self.dropout(out)
        out = self.fc4(out)  # (batch_size, 1)
        
        return out.squeeze(-1)  # (batch_size,)


def fetch_recent_btc_prices(num_minutes: int = 7200) -> list:
    """
    Fetch recent BTC prices from Binance API.
    
    Args:
        num_minutes: Number of 1-minute candles to fetch (default: 7200 = 5 days)
    
    Returns:
        List of close prices (most recent last)
    """
    url = "https://api.binance.us/api/v3/klines"
    
    # Calculate time range: need num_minutes of data
    end_time = datetime.now()
    start_time = end_time - timedelta(minutes=num_minutes + 10)  # Add buffer for API delays
    
    logger.info(f"Fetching {num_minutes} minutes of BTC price data...")
    logger.info(f"Time range: {start_time.strftime('%Y-%m-%d %H:%M:%S')} to {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    all_klines = []
    current_start = start_time
    batch_size = 1000  # Binance allows up to 1000 klines per request
    
    while current_start < end_time and len(all_klines) < num_minutes:
        current_end = min(current_start + timedelta(minutes=batch_size - 1), end_time)
        
        params = {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "startTime": int(current_start.timestamp() * 1000),
            "endTime": int(current_end.timestamp() * 1000),
            "limit": batch_size
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            klines = response.json()
            
            if not klines:
                break
            
            all_klines.extend(klines)
            
            # Update start time for next batch
            if klines:
                last_time = klines[-1][0]
                current_start = datetime.fromtimestamp(last_time / 1000) + timedelta(milliseconds=1)
            
            # Rate limiting
            import time
            time.sleep(0.1)
            
        except Exception as e:
            logger.error(f"Error fetching klines: {e}")
            import time
            time.sleep(1)
            continue
    
    if len(all_klines) < num_minutes:
        logger.warning(f"⚠️  Only fetched {len(all_klines)} candles, need {num_minutes}")
        logger.warning("⚠️  Using available data, prediction may be less accurate")
    
    # Extract close prices (index 4 in kline array)
    # Kline format: [timestamp, open, high, low, close, volume, ...]
    prices = [float(kline[4]) for kline in all_klines]
    
    # Take only the last num_minutes prices
    prices = prices[-num_minutes:] if len(prices) > num_minutes else prices
    
    logger.info(f"✅ Fetched {len(prices)} prices")
    logger.info(f"   Current price: ${prices[-1]:.2f}")
    
    return prices


def normalize_z_score(prices: list, mean: float = None, std: float = None) -> tuple:
    """
    Normalize prices using z-score normalization.
    
    Args:
        prices: List of prices
        mean: Optional mean (if None, computed from prices)
        std: Optional std (if None, computed from prices)
    
    Returns:
        Tuple of (normalized_prices, mean, std)
    """
    prices_array = np.array(prices, dtype=np.float32)
    
    if mean is None:
        mean = float(np.mean(prices_array))
    if std is None:
        std = float(np.std(prices_array))
    
    if std == 0:
        return prices_array, mean, std
    
    normalized = (prices_array - mean) / std
    return normalized, mean, std


def denormalize_z_score(normalized: float, mean: float, std: float) -> float:
    """
    Denormalize price using z-score normalization.
    
    Args:
        normalized: Normalized value
        mean: Mean used for normalization
        std: Std used for normalization
    
    Returns:
        Denormalized price
    """
    return normalized * std + mean


def load_model(model_path: str, device: str = 'cpu') -> nn.Module:
    """
    Load trained model from .pt file.
    
    Args:
        model_path: Path to .pt model file
        device: Device to load model on
    
    Returns:
        Loaded model in eval mode
    """
    logger.info(f"Loading model from: {model_path}")
    
    # Model hyperparameters (must match training)
    model = BTCLSTMModel(
        input_size=1,
        hidden_size=256,
        num_layers=3,
        dropout=0.3,
        bidirectional=True
    )
    
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    logger.info("✅ Model loaded successfully")
    return model


def predict_price(model: nn.Module, prices: list, device: str = 'cpu', use_dataset_stats: bool = True) -> dict:
    """
    Predict BTC price 1 hour later.
    
    Args:
        model: Trained LSTM model
        prices: List of 7200 recent prices (close prices)
        device: Device to run prediction on
        use_dataset_stats: If True, try to load normalization stats from dataset
    
    Returns:
        Dictionary with prediction and metadata
    """
    if len(prices) < 7200:
        logger.warning(f"⚠️  Only {len(prices)} prices provided, padding with last price")
        # Pad with last price if needed
        prices = [prices[0]] * (7200 - len(prices)) + prices
    
    # Take exactly 7200 prices
    prices = prices[-7200:]
    
    # Try to load normalization stats from dataset if available
    norm_mean = None
    norm_std = None
    
    if use_dataset_stats:
        try:
            dataset_path = Path(__file__).parent.absolute() / "btcusd_dataset.data"
            if dataset_path.exists():
                logger.info("Loading normalization stats from dataset...")
                # Try loading with pickle first (new format), then torch.load (old format)
                data = None
                try:
                    import pickle
                    with open(str(dataset_path), 'rb') as f:
                        data = pickle.load(f)
                    logger.info("Loaded dataset with pickle format")
                except (pickle.UnpicklingError, EOFError, TypeError, Exception) as e:
                    # Fallback to torch.load (old format)
                    try:
                        data = torch.load(str(dataset_path), map_location='cpu')
                        logger.info("Loaded dataset with torch format")
                    except Exception as e2:
                        logger.warning(f"Could not load dataset with pickle or torch: {e2}")
                        data = None
                
                if data is not None:
                    # Calculate stats from dataset
                    all_prices = []
                    # Sample windows for speed (use first 1000 or all if less)
                    sample_size = min(1000, len(data))
                    for window in data[:sample_size]:
                        if len(window) >= 2:
                            # Handle both tensor and numpy formats
                            x_data = window[0][0]
                            if isinstance(x_data, torch.Tensor):
                                x_prices = x_data.numpy()
                            else:
                                x_prices = np.array(x_data)
                            all_prices.extend(x_prices.tolist())
                    
                    if all_prices:
                        norm_mean = float(np.mean(all_prices))
                        norm_std = float(np.std(all_prices))
                        logger.info(f"✅ Loaded stats from dataset: mean={norm_mean:.2f}, std={norm_std:.2f}")
                    else:
                        logger.warning("No price data found in dataset, using stats from current price data")
                else:
                    logger.warning("Could not load dataset file, using stats from current price data")
        except Exception as e:
            logger.warning(f"Could not load dataset stats: {e}")
            logger.info("Using stats from current price data")
    
    # Normalize prices
    normalized_prices, mean, std = normalize_z_score(prices, mean=norm_mean, std=norm_std)
    
    # Convert to tensor: (1, 7200, 1) - batch_size=1, seq_len=7200, features=1
    input_tensor = torch.tensor(normalized_prices, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
    input_tensor = input_tensor.to(device)
    
    # Make prediction
    logger.info("Making prediction...")
    with torch.no_grad():
        prediction_norm = model(input_tensor)
        prediction_norm = prediction_norm.cpu().item()
    
    # Denormalize prediction
    predicted_price = denormalize_z_score(prediction_norm, mean, std)
    current_price = prices[-1]
    
    # Calculate change
    price_change = predicted_price - current_price
    price_change_percent = (price_change / current_price) * 100
    
    result = {
        'current_price': float(current_price),
        'predicted_price': float(predicted_price),
        'price_change': float(price_change),
        'price_change_percent': float(price_change_percent),
        'prediction_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'target_time': (datetime.now() + timedelta(hours=1)).strftime('%Y-%m-%d %H:%M:%S'),
        'normalization_mean': float(mean),
        'normalization_std': float(std)
    }
    
    return result


def main():
    """Main prediction function."""
    parser = argparse.ArgumentParser(description="BTC 1h-ahead price predictor")
    parser.add_argument(
        "--values-only",
        action="store_true",
        help="Print only current_price and predicted_price (two numbers) with no labels/logs",
    )
    args = parser.parse_args()

    # If values-only, reduce logging noise
    if args.values_only:
        logger.setLevel(logging.ERROR)
    
    # Configuration
    MODEL_PATH = Path(__file__).parent.absolute() / "btcusd_dataset_lstm_model.pt"
    NUM_PRICES = 7200  # 5 days of 1-minute data
    
    # Check if model exists
    if not MODEL_PATH.exists():
        logger.error(f"❌ Model file not found: {MODEL_PATH}")
        logger.error("Please train the model first using multi_model.py")
        sys.exit(1)
    
    # Device selection
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        # Fetch recent prices
        prices = fetch_recent_btc_prices(num_minutes=NUM_PRICES)
        
        if len(prices) < NUM_PRICES:
            logger.warning(f"⚠️  Warning: Only {len(prices)} prices available (need {NUM_PRICES})")
        
        # Load model
        model = load_model(str(MODEL_PATH), device=device)
        
        # Make prediction
        result = predict_price(model, prices, device=device)
        
        # Output only the result as JSON
        print(json.dumps(result))
        return result
        
    except Exception as e:
        logger.error(f"❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

