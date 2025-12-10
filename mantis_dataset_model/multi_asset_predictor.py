#!/usr/bin/env python3
"""
Multi-Asset Price Predictor (7 tickers)

Fetches the last 7200 1-minute close prices for each ticker from Yahoo Finance
and predicts the price 1 hour ahead using the corresponding trained LSTM model.

Output: JSON array with one object per ticker:
[
  {
    "name": "EURUSD-1H-BINARY",
    "ticker": "EURUSD",
    "current_price": ...,
    "predicted_price": ...,
    "price_change": ...,
    "price_change_percent": ...,
    "prediction_time": "...",
    "target_time": "..."
  },
  ...
]

Assumptions:
- Model files are located alongside this script, named:
    <ticker_lower>_dataset_lstm_model.pt
  e.g., eurusd_dataset_lstm_model.pt, xauusd_dataset_lstm_model.pt, etc.
- Each model uses the same ETHLSTMModel architecture as in training.
"""

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

try:
    import yfinance as yf
except ImportError:
    print("Missing dependency: yfinance. Install with `pip install yfinance`.", file=sys.stderr)
    sys.exit(1)


# ----------------------------
# Model architecture (shared)
# ----------------------------
class ETHLSTMModel(nn.Module):
    """LSTM model (same architecture as training)."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        super(ETHLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.lstm_output_size = hidden_size * 2 if bidirectional else hidden_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.fc1 = nn.Linear(self.lstm_output_size, self.lstm_output_size)
        self.fc2 = nn.Linear(self.lstm_output_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc4 = nn.Linear(hidden_size // 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(self.lstm_output_size)

    def forward(self, x):
        num_directions = 2 if self.bidirectional else 1
        batch_size = x.size(0)
        h0 = torch.zeros(
            self.num_layers * num_directions,
            batch_size,
            self.hidden_size,
            dtype=x.dtype,
            device=x.device,
        )
        c0 = torch.zeros(
            self.num_layers * num_directions,
            batch_size,
            self.hidden_size,
            dtype=x.dtype,
            device=x.device,
        )
        lstm_out, _ = self.lstm(x, (h0, c0))
        last_output = lstm_out[:, -1, :]
        out = self.layer_norm(last_output)
        out = self.dropout(out)
        out = torch.relu(self.fc1(out))
        out = self.dropout(out)
        out = torch.relu(self.fc2(out))
        out = self.dropout(out)
        out = torch.relu(self.fc3(out))
        out = self.dropout(out)
        out = self.fc4(out)
        return out.squeeze(-1)


# ----------------------------
# Helpers
# ----------------------------
def fetch_prices_yahoo(ticker: str, points: int = 7200) -> np.ndarray:
    """
    Fetch close prices from Yahoo Finance (1m interval).
    Yahoo allows ~7d of 1m data; 7200 minutes ≈ 5 days.
    """
    # yfinance ticker symbols for forex/commodities often need suffixes
    yf_symbol_map = {
        "EURUSD": "EURUSD=X",
        "GBPUSD": "GBPUSD=X",
        "CADUSD": "CADUSD=X",
        "NZDUSD": "NZDUSD=X",
        "CHFUSD": "CHFUSD=X",
        # Yahoo often misses XAUUSD/XAGUSD; fallback to futures symbols
        "XAUUSD": "GC=F",
        "XAGUSD": "SI=F",
    }
    yf_symbol = yf_symbol_map.get(ticker, ticker)

    data = yf.download(
        tickers=yf_symbol,
        period="7d",
        interval="1m",
        progress=False,
        auto_adjust=False,  # avoid futurewarning and keep raw closes
    )
    if "Close" not in data or data["Close"].dropna().empty:
        raise RuntimeError(f"No price data for {ticker} from Yahoo Finance symbol {yf_symbol}")

    closes = data["Close"].dropna().to_numpy(dtype=np.float32).reshape(-1)
    if closes.size == 0:
        raise RuntimeError(f"No price data for {ticker} from Yahoo Finance symbol {yf_symbol}")

    # Ensure we have exactly `points` values (pad with first value if needed)
    if closes.size < points:
        pad = np.full(points - closes.size, closes[0], dtype=np.float32)
        closes = np.concatenate([pad, closes])
    else:
        closes = closes[-points:]
    return closes


def normalize_z(prices: np.ndarray) -> tuple[np.ndarray, float, float]:
    mean = float(np.mean(prices))
    std = float(np.std(prices))
    if std == 0:
        return prices.astype(np.float32), mean, std
    normed = (prices - mean) / std
    return normed.astype(np.float32), mean, std


def denormalize_z(value: float, mean: float, std: float) -> float:
    return value * std + mean


def load_model(model_path: Path, device: str) -> nn.Module:
    model = ETHLSTMModel(
        input_size=1,
        hidden_size=256,
        num_layers=3,
        dropout=0.3,
        bidirectional=True,
    )
    state = torch.load(str(model_path), map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def predict_one(ticker_name: str, ticker: str, model_path: Path, device: str) -> dict:
    prices = fetch_prices_yahoo(ticker)
    norm_prices, mean, std = normalize_z(prices)

    # Ensure shape is (batch=1, seq_len, features=1)
    x = torch.from_numpy(norm_prices.reshape(1, -1, 1)).to(torch.float32)
    x = x.to(device)

    model = load_model(model_path, device)

    with torch.no_grad():
        pred_norm = model(x).cpu().item()

    predicted_price = denormalize_z(pred_norm, mean, std)
    current_price = float(prices[-1])
    price_change = predicted_price - current_price
    price_change_percent = (price_change / current_price) * 100

    return {
        "name": ticker_name,
        "ticker": ticker,
        "current_price": float(current_price),
        "predicted_price": float(predicted_price),
        "price_change": float(price_change),
        "price_change_percent": float(price_change_percent),
        "prediction_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "target_time": (datetime.now() + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
    }


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Predict 1h-ahead prices for 7 assets.")
    parser.add_argument(
        "--output",
        choices=["json", "lines"],
        default="json",
        help="json: single JSON array; lines: one JSON per line",
    )
    args = parser.parse_args()

    tickers = [
        {"name": "EURUSD-1H-BINARY", "ticker": "EURUSD"},
        {"name": "GBPUSD-1H-BINARY", "ticker": "GBPUSD"},
        {"name": "CADUSD-1H-BINARY", "ticker": "CADUSD"},
        {"name": "NZDUSD-1H-BINARY", "ticker": "NZDUSD"},
        {"name": "CHFUSD-1H-BINARY", "ticker": "CHFUSD"},
        {"name": "XAUUSD-1H-BINARY", "ticker": "XAUUSD"},
        {"name": "XAGUSD-1H-BINARY", "ticker": "XAGUSD"},
    ]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_dir = Path(__file__).parent

    results = []
    for entry in tickers:
        model_filename = f"{entry['ticker'].lower()}_dataset_lstm_model.pt"
        model_path = base_dir / model_filename
        if not model_path.exists():
            print(f"Model file not found for {entry['ticker']}: {model_path}", file=sys.stderr)
            continue
        try:
            res = predict_one(entry["name"], entry["ticker"], model_path, device)
            results.append(res)
        except Exception as e:
            print(f"Error predicting {entry['ticker']}: {e}", file=sys.stderr)
            continue

    if args.output == "json":
        print(json.dumps(results))
    else:
        for res in results:
            print(json.dumps(res))


if __name__ == "__main__":
    main()

