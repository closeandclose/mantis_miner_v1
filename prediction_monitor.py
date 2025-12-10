#!/usr/bin/env python3
"""
Prediction Accuracy Monitor

Tracks prediction accuracy over time by:
1. Recording predictions made by the miner
2. Fetching actual prices after the prediction window
3. Calculating metrics (AUC, accuracy, MAE, etc.)
4. Logging results for analysis

This helps assess model quality and optimize for higher incentives.
"""

import json
import time
import aiohttp
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, mean_absolute_error, mean_squared_error

import config


class PredictionMonitor:
    """Monitor prediction accuracy over time."""
    
    def __init__(self, log_file: str = "prediction_accuracy.jsonl"):
        self.log_file = Path(log_file)
        self.pending_predictions: Dict[str, List[Dict]] = defaultdict(list)
        self.completed_predictions: List[Dict] = []
        self.price_cache: Dict[str, Dict[str, float]] = {}  # ticker -> {timestamp: price}
        
    def record_prediction(
        self,
        ticker: str,
        predicted_price: float,
        current_price: float,
        bullish_score: float,
        timestamp: Optional[datetime] = None
    ):
        """
        Record a prediction for later evaluation.
        
        Args:
            ticker: Asset ticker (e.g., "ETH", "BTC", "EURUSD")
            predicted_price: Predicted price 1 hour ahead
            current_price: Current price at prediction time
            bullish_score: Bullish score (price_change_percent)
            timestamp: Prediction timestamp (defaults to now)
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        prediction = {
            "ticker": ticker,
            "timestamp": timestamp.isoformat(),
            "current_price": current_price,
            "predicted_price": predicted_price,
            "bullish_score": bullish_score,
            "predicted_direction": 1 if bullish_score > 0 else -1,
            "predicted_change_percent": bullish_score,
        }
        
        self.pending_predictions[ticker].append(prediction)
        
        # Keep only last 1000 pending predictions per ticker
        if len(self.pending_predictions[ticker]) > 1000:
            self.pending_predictions[ticker] = self.pending_predictions[ticker][-1000:]
    
    async def fetch_current_prices(self, session: aiohttp.ClientSession) -> Dict[str, float]:
        """Fetch current prices from the validator's price source."""
        try:
            async with session.get(config.PRICE_DATA_URL, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                resp.raise_for_status()
                
                # Handle content-type issues - try to parse as JSON regardless of mimetype
                try:
                    # First try the standard JSON method
                    data = await resp.json()
                except Exception:
                    # If that fails, read as text and parse manually
                    text = await resp.text()
                    if not text or not text.strip():
                        return {}
                    import json
                    data = json.loads(text)
                
                prices = data.get("prices", {}) or {}
                
                # Map price_key to ticker if needed
                result = {}
                for challenge in config.CHALLENGES:
                    ticker = challenge["ticker"]
                    price_key = challenge.get("price_key", ticker)
                    if price_key in prices:
                        try:
                            result[ticker] = float(prices[price_key])
                        except (ValueError, TypeError):
                            pass
                
                return result
        except Exception as e:
            # Only print warning if it's not a common/expected error
            error_str = str(e)
            if "mimetype" not in error_str.lower() and "json" not in error_str.lower():
                print(f"⚠️  Warning: Failed to fetch prices: {e}")
            return {}
    
    async def evaluate_pending_predictions(self, session: aiohttp.ClientSession):
        """
        Evaluate predictions that are 1+ hours old.
        
        Compares predicted prices to actual prices and calculates metrics.
        """
        current_prices = await self.fetch_current_prices(session)
        if not current_prices:
            return
        
        now = datetime.now()
        evaluated_count = 0
        
        for ticker, predictions in list(self.pending_predictions.items()):
            if ticker not in current_prices:
                continue
            
            actual_price = current_prices[ticker]
            
            # Evaluate predictions that are 1+ hours old
            remaining = []
            for pred in predictions:
                pred_time = datetime.fromisoformat(pred["timestamp"])
                age_hours = (now - pred_time).total_seconds() / 3600
                
                if age_hours >= 1.0:  # 1 hour has passed
                    # Calculate actual outcome
                    actual_change = (actual_price - pred["current_price"]) / pred["current_price"]
                    actual_direction = 1 if actual_change > 0 else -1
                    
                    # Add evaluation metrics
                    pred["actual_price"] = actual_price
                    pred["actual_change_percent"] = actual_change
                    pred["actual_direction"] = actual_direction
                    pred["age_hours"] = age_hours
                    pred["evaluated_at"] = now.isoformat()
                    
                    # Prediction accuracy metrics
                    pred["direction_correct"] = (pred["predicted_direction"] == actual_direction)
                    pred["price_error"] = abs(pred["predicted_price"] - actual_price)
                    pred["price_error_percent"] = abs(pred["predicted_price"] - actual_price) / actual_price * 100
                    
                    self.completed_predictions.append(pred)
                    evaluated_count += 1
                else:
                    remaining.append(pred)
            
            self.pending_predictions[ticker] = remaining
        
        if evaluated_count > 0:
            print(f"✅ Evaluated {evaluated_count} predictions")
            self._save_results()
    
    def calculate_metrics(self, ticker: Optional[str] = None, last_n: int = 100) -> Dict:
        """
        Calculate accuracy metrics from completed predictions.
        
        Args:
            ticker: Filter by ticker (None for all)
            last_n: Use last N predictions
            
        Returns:
            Dictionary with metrics (AUC, accuracy, MAE, etc.)
        """
        predictions = self.completed_predictions
        
        if ticker:
            predictions = [p for p in predictions if p["ticker"] == ticker]
        
        if not predictions:
            return {"error": "No completed predictions"}
        
        # Use most recent predictions
        predictions = predictions[-last_n:]
        
        # Extract arrays
        predicted_directions = np.array([p["predicted_direction"] for p in predictions])
        actual_directions = np.array([p["actual_direction"] for p in predictions])
        predicted_scores = np.array([p["bullish_score"] for p in predictions])
        actual_changes = np.array([p["actual_change_percent"] for p in predictions])
        predicted_prices = np.array([p["predicted_price"] for p in predictions])
        actual_prices = np.array([p["actual_price"] for p in predictions])
        
        # Binary classification metrics
        direction_accuracy = accuracy_score(actual_directions, predicted_directions)
        
        # AUC calculation (convert directions to 0/1 for sklearn)
        try:
            # Use bullish_score as probability-like score
            y_true_binary = (actual_directions > 0).astype(int)
            y_score = (predicted_scores + 1) / 2  # Normalize [-1, 1] to [0, 1]
            
            if len(np.unique(y_true_binary)) > 1:  # Need both classes
                auc = roc_auc_score(y_true_binary, y_score)
            else:
                auc = 0.5  # Cannot calculate AUC with only one class
        except Exception as e:
            auc = 0.5
            print(f"⚠️  Warning: AUC calculation failed: {e}")
        
        # Regression metrics
        mae = mean_absolute_error(actual_prices, predicted_prices)
        rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
        mae_percent = np.mean(np.abs((predicted_prices - actual_prices) / actual_prices)) * 100
        
        # Correlation
        try:
            correlation = np.corrcoef(predicted_scores, actual_changes)[0, 1]
        except:
            correlation = 0.0
        
        return {
            "ticker": ticker or "ALL",
            "n_predictions": len(predictions),
            "direction_accuracy": round(direction_accuracy, 4),
            "auc": round(auc, 4),
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "mae_percent": round(mae_percent, 4),
            "correlation": round(correlation, 4),
            "avg_predicted_score": round(float(np.mean(predicted_scores)), 4),
            "avg_actual_change": round(float(np.mean(actual_changes)), 4),
        }
    
    def get_summary(self, last_n: int = 100) -> Dict:
        """Get summary metrics for all tickers."""
        summary = {
            "overall": self.calculate_metrics(ticker=None, last_n=last_n),
            "by_ticker": {}
        }
        
        # Get unique tickers
        tickers = set(p["ticker"] for p in self.completed_predictions)
        
        for ticker in tickers:
            metrics = self.calculate_metrics(ticker=ticker, last_n=last_n)
            if "error" not in metrics:
                summary["by_ticker"][ticker] = metrics
        
        return summary
    
    def _save_results(self):
        """Save completed predictions to log file."""
        try:
            with open(self.log_file, "a") as f:
                for pred in self.completed_predictions[-100:]:  # Save last 100
                    f.write(json.dumps(pred) + "\n")
        except Exception as e:
            print(f"⚠️  Warning: Failed to save results: {e}")
    
    def load_results(self):
        """Load completed predictions from log file."""
        if not self.log_file.exists():
            return
        
        try:
            with open(self.log_file, "r") as f:
                for line in f:
                    try:
                        pred = json.loads(line.strip())
                        self.completed_predictions.append(pred)
                    except json.JSONDecodeError:
                        continue
            
            # Keep only last 10000 predictions in memory
            if len(self.completed_predictions) > 10000:
                self.completed_predictions = self.completed_predictions[-10000:]
            
            print(f"✅ Loaded {len(self.completed_predictions)} completed predictions")
        except Exception as e:
            print(f"⚠️  Warning: Failed to load results: {e}")
    
    def print_summary(self, last_n: int = 100):
        """Print a formatted summary of prediction accuracy."""
        summary = self.get_summary(last_n=last_n)
        
        print("\n" + "="*70)
        print("PREDICTION ACCURACY SUMMARY")
        print("="*70)
        
        overall = summary["overall"]
        if "error" in overall:
            print("❌ No completed predictions yet. Run miner for 1+ hour to see results.")
            return
        
        print(f"\n📊 Overall Metrics (last {overall['n_predictions']} predictions):")
        print(f"   Direction Accuracy: {overall['direction_accuracy']*100:.2f}%")
        print(f"   AUC: {overall['auc']:.4f} {'✅' if overall['auc'] > 0.60 else '⚠️' if overall['auc'] > 0.50 else '❌'}")
        print(f"   MAE: {overall['mae']:.6f} ({overall['mae_percent']:.2f}%)")
        print(f"   RMSE: {overall['rmse']:.6f}")
        print(f"   Correlation: {overall['correlation']:.4f}")
        print(f"   Avg Predicted Score: {overall['avg_predicted_score']:.4f}")
        print(f"   Avg Actual Change: {overall['avg_actual_change']:.4f}")
        
        print(f"\n📈 By Ticker (last {last_n} predictions per ticker):")
        for ticker, metrics in sorted(summary["by_ticker"].items()):
            auc_status = "✅" if metrics['auc'] > 0.60 else "⚠️" if metrics['auc'] > 0.50 else "❌"
            print(f"   {ticker:8s}: AUC={metrics['auc']:.4f} {auc_status}, "
                  f"Acc={metrics['direction_accuracy']*100:.2f}%, "
                  f"MAE%={metrics['mae_percent']:.2f}%, "
                  f"n={metrics['n_predictions']}")
        
        print("\n" + "="*70)
        print("Legend:")
        print("  ✅ AUC > 0.60: Competitive (likely top-K selection)")
        print("  ⚠️  AUC 0.50-0.60: Borderline (may be in top-K)")
        print("  ❌ AUC < 0.50: Poor (unlikely to get incentives)")
        print("="*70 + "\n")


# Global monitor instance
_monitor: Optional[PredictionMonitor] = None


def get_monitor() -> PredictionMonitor:
    """Get or create global monitor instance."""
    global _monitor
    if _monitor is None:
        _monitor = PredictionMonitor()
        _monitor.load_results()
    return _monitor


async def monitor_loop(interval_seconds: int = 300):
    """Background task to evaluate predictions periodically."""
    monitor = get_monitor()
    
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                await monitor.evaluate_pending_predictions(session)
            except Exception as e:
                print(f"⚠️  Warning: Monitor evaluation error: {e}")
            
            await asyncio.sleep(interval_seconds)


if __name__ == "__main__":
    # Standalone mode: print summary
    monitor = PredictionMonitor()
    monitor.load_results()
    monitor.print_summary(last_n=100)

