#!/usr/bin/env python3
"""
Bullish Score Predictor

Runs:
- eth_predictor.py   -> single-result JSON
- btc_predictor.py    -> single-result JSON
- multi_asset_predictor.py -> array of 7 results JSON

Collects the 9 price_change_percent values (ETH, BTC + 7 assets) and outputs
one JSON array of 9 floats: [ETH, BTC, EURUSD, GBPUSD, CADUSD, NZDUSD, CHFUSD, XAUUSD, XAGUSD]
"""

import json
import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError


def run_script(cmd, max_retries=3, timeout=60):
    """Run a command with retry logic and return parsed JSON stdout."""
    for attempt in range(max_retries):
        try:
            out = subprocess.check_output(
                cmd, 
                cwd=str(Path(__file__).parent), 
                text=True,
                timeout=timeout,
                stderr=subprocess.PIPE
            )
            return json.loads(out.strip())
        except subprocess.TimeoutExpired:
            if attempt < max_retries - 1:
                print(f"Timeout running {' '.join(cmd)}, retrying... (attempt {attempt + 1}/{max_retries})", file=sys.stderr)
                time.sleep(1 * (attempt + 1))  # Exponential backoff
            else:
                print(f"Error: Timeout after {max_retries} attempts running {' '.join(cmd)}", file=sys.stderr)
        except subprocess.CalledProcessError as e:
            if attempt < max_retries - 1:
                print(f"Error running {' '.join(cmd)}: {e}, retrying... (attempt {attempt + 1}/{max_retries})", file=sys.stderr)
                time.sleep(1 * (attempt + 1))  # Exponential backoff
            else:
                print(f"Error running {' '.join(cmd)} after {max_retries} attempts: {e}", file=sys.stderr)
        except json.JSONDecodeError as e:
            print(f"Failed to parse JSON from {' '.join(cmd)}: {e}", file=sys.stderr)
            return None
    return None


def main():
    base_dir = Path(__file__).parent

    # Run predictions in parallel for faster execution
    eth_script = [sys.executable, str(base_dir / "eth_predictor.py")]
    btc_script = [sys.executable, str(base_dir / "btc_predictor.py")]
    multi_script = [sys.executable, str(base_dir / "multi_asset_predictor.py"), "--output", "json"]
    
    eth_result = None
    btc_result = None
    multi_results = None
    
    # Use ThreadPoolExecutor to run all predictions in parallel
    with ThreadPoolExecutor(max_workers=3) as executor:
        eth_future = executor.submit(run_script, eth_script)
        btc_future = executor.submit(run_script, btc_script)
        multi_future = executor.submit(run_script, multi_script)
        
        try:
            eth_result = eth_future.result(timeout=60)
            btc_result = btc_future.result(timeout=60)
            multi_results = multi_future.result(timeout=60)
        except FutureTimeoutError:
            print("Error: Prediction timeout", file=sys.stderr)

    # Build array in order: [ETH, BTC, EURUSD, GBPUSD, CADUSD, NZDUSD, CHFUSD, XAUUSD, XAGUSD]
    percents = []
    
    # First element: ETH
    if eth_result and isinstance(eth_result, dict):
        try:
            eth_pct = float(eth_result.get("price_change_percent", 0.0))
        except (ValueError, TypeError):
            eth_pct = 0.0
    else:
        eth_pct = 0.0
    percents.append(eth_pct)
    
    # Second element: BTC
    if btc_result and isinstance(btc_result, dict):
        try:
            btc_pct = float(btc_result.get("price_change_percent", 0.0))
        except (ValueError, TypeError):
            btc_pct = 0.0
    else:
        btc_pct = 0.0
    percents.append(btc_pct)
    
    # Remaining 7 elements: forex/commodity pairs from multi_asset_predictor
    # Ensure correct order: [EURUSD, GBPUSD, CADUSD, NZDUSD, CHFUSD, XAUUSD, XAGUSD]
    FOREX_ORDER = ["EURUSD", "GBPUSD", "CADUSD", "NZDUSD", "CHFUSD", "XAUUSD", "XAGUSD"]
    
    if multi_results and isinstance(multi_results, list):
        # Create a dict for easy lookup by ticker
        results_dict = {}
        for r in multi_results:
            if isinstance(r, dict):
                ticker = r.get("ticker", "")
                try:
                    pct = float(r.get("price_change_percent", 0.0))
                    results_dict[ticker] = pct
                except (ValueError, TypeError):
                    pass
        
        # Add in correct order, using 0.0 if ticker is missing
        for ticker in FOREX_ORDER:
            percents.append(results_dict.get(ticker, 0.0))
    else:
        # Pad with zeros if multi_results failed
        percents.extend([0.0] * 7)

    print(json.dumps(percents))


if __name__ == "__main__":
    main()
