#!/usr/bin/env python3
"""
EURUSD Dataset Generator using EODHD API
Generates a sliding window dataset with 5-day windows (7200 minutes) and 1-hour future price.
Uses EODHD API for data fetching.

SPEED & MEMORY OPTIMIZATIONS:
- NumPy arrays for faster price processing
- HTTP session reuse for faster API requests
- Efficient tensor creation with batch operations
- Memory-efficient window creation using views
- Periodic garbage collection
- Optimized data structures
"""

import numpy as np
import torch
import requests
from datetime import datetime, timedelta
from typing import List
import time
import os
from pathlib import Path
from dotenv import load_dotenv
import gc

# ============================================================================
# USER CONFIGURATION: choose which symbol to generate
# Supported symbols map to their EODHD codes
# Examples: "EURUSD", "GBPUSD", "CADUSD", "NZDUSD", "CHFUSD", "XAUUSD", "XAGUSD"
# ============================================================================
SUPPORTED_SYMBOLS = {
    "EURUSD": "EURUSD.FOREX",
    "GBPUSD": "GBPUSD.FOREX",
    "CADUSD": "CADUSD.FOREX",
    "NZDUSD": "NZDUSD.FOREX",
    "CHFUSD": "CHFUSD.FOREX",
    "XAUUSD": "XAUUSD.FOREX",
    "XAGUSD": "XAGUSD.FOREX",
    # Add more here if needed
}

# Change this to any key in SUPPORTED_SYMBOLS to generate that dataset
SELECTED_SYMBOL = "XAGUSD"
# ============================================================================

# Resolve symbol and EODHD code from selection (fallback to EURUSD)
SYMBOL = SELECTED_SYMBOL.upper() if SELECTED_SYMBOL.upper() in SUPPORTED_SYMBOLS else "EURUSD"
EODHD_SYMBOL = SUPPORTED_SYMBOLS[SYMBOL]


def fetch_forex_klines_eodhd(start_time: datetime, end_time: datetime) -> List[List]:
    """
    Fetch 1-minute klines from EODHD API for EURUSD.
    
    Args:
        start_time: Start datetime
        end_time: End datetime
    
    Returns:
        List of klines (each kline is a list with close price at index 4)
    """
    # Load API token from .env file
    load_dotenv()
    api_token = os.getenv('EODHD_API_TOKEN')
    
    if not api_token:
        raise ValueError("EODHD_API_TOKEN not found in .env file. Please add it.")
    
    url = f"https://eodhd.com/api/intraday/{EODHD_SYMBOL}"
    all_klines = []
    
    # SPEED OPTIMIZATION: Use session for connection pooling (faster API requests)
    session = requests.Session()
    
    # EODHD allows maximum 120 days for 1-minute interval data
    max_days_per_request = 120
    current_start = start_time
    
    print(f"Fetching {SYMBOL} price data from {start_time} to {end_time}...")
    print(f"Using EODHD API with symbol: {EODHD_SYMBOL}")
    print(f"API token: {api_token[:10]}...")
    
    while current_start < end_time:
        # Calculate end time for this batch (max 120 days)
        current_end = min(current_start + timedelta(days=max_days_per_request - 1), end_time)
        
        # Convert to Unix timestamps
        from_timestamp = int(current_start.timestamp())
        to_timestamp = int(current_end.timestamp())
        
        params = {
            "interval": "1m",
            "api_token": api_token,
            "fmt": "json",
            "from": from_timestamp,
            "to": to_timestamp
        }
        
        try:
            # SPEED OPTIMIZATION: Use session.get for connection reuse
            response = session.get(url, params=params, timeout=30)
            response.raise_for_status()
            response_data = response.json()
            
            # Handle different response formats
            # EODHD API may return a list directly or a dict with 'data' key
            if isinstance(response_data, dict):
                data = response_data.get("data", [])
                if not data:
                    # Try other common keys
                    data = response_data.get("items", [])
                    if not data:
                        data = list(response_data.values())[0] if response_data else []
            else:
                data = response_data
            
            # Ensure data is a list
            if not isinstance(data, list):
                print(f"  Unexpected response format for period {current_start} to {current_end}")
                current_start = current_end + timedelta(seconds=1)
                continue
            
            if not data or len(data) == 0:
                print(f"  No data returned for period {current_start} to {current_end}")
                current_start = current_end + timedelta(seconds=1)
                continue
            
            # Convert EODHD format to kline format similar to Binance
            # EODHD response: [{"timestamp": ..., "datetime": ..., "open": ..., "high": ..., "low": ..., "close": ..., "volume": ...}, ...]
            batch_klines = []
            for candle in data:
                if not isinstance(candle, dict):
                    continue
                
                # Parse timestamp - could be in seconds or milliseconds
                timestamp = candle.get("timestamp", 0)
                if not timestamp:
                    # Try parsing from datetime string if timestamp not available
                    datetime_str = candle.get("datetime", "")
                    if datetime_str:
                        try:
                            dt = datetime.fromisoformat(datetime_str.replace('Z', '+00:00'))
                            timestamp = dt.timestamp()
                        except:
                            continue
                
                # Check if timestamp is in seconds (typical for EODHD) or milliseconds
                if timestamp < 10000000000:  # Less than year 2286 in seconds, likely seconds
                    timestamp_ms = int(timestamp * 1000)
                else:
                    timestamp_ms = int(timestamp)
                
                # Get price values with fallback for different field name variations
                open_price = float(candle.get("open", candle.get("Open", 0)))
                high_price = float(candle.get("high", candle.get("High", 0)))
                low_price = float(candle.get("low", candle.get("Low", 0)))
                close_price = float(candle.get("close", candle.get("Close", 0)))
                volume = float(candle.get("volume", candle.get("Volume", 0)))
                
                # Skip invalid data
                if close_price == 0:
                    continue
                
                batch_klines.append([
                    timestamp_ms,      # Open time (timestamp in milliseconds)
                    open_price,        # Open
                    high_price,        # High
                    low_price,         # Low
                    close_price,       # Close (index 4)
                    volume,            # Volume
                ])
            
            # Sort by timestamp to ensure chronological order
            batch_klines.sort(key=lambda x: x[0])
            all_klines.extend(batch_klines)
            
            print(f"  Fetched {len(batch_klines)} klines from {current_start} to {current_end} (total: {len(all_klines)})...")
            
            # Rate limiting - be respectful to API
            time.sleep(0.1)
            
            # Update start time for next batch
            if batch_klines:
                last_timestamp_ms = batch_klines[-1][0]
                current_start = datetime.fromtimestamp(last_timestamp_ms / 1000) + timedelta(seconds=1)
            else:
                current_start = current_end + timedelta(seconds=1)
            
        except Exception as e:
            print(f"Error fetching klines from {current_start} to {current_end}: {e}")
            time.sleep(1)
            # Move forward to avoid infinite loop
            current_start = current_end + timedelta(seconds=1)
            continue
    
    # Final sort to ensure all klines are in chronological order
    all_klines.sort(key=lambda x: x[0])
    
    # MEMORY OPTIMIZATION: Close session to free resources
    session.close()
    
    print(f"Total klines fetched for {SYMBOL}: {len(all_klines)}")
    if all_klines:
        first_time = datetime.fromtimestamp(all_klines[0][0] / 1000)
        last_time = datetime.fromtimestamp(all_klines[-1][0] / 1000)
        print(f"Data range: {first_time} to {last_time}")
    
    return all_klines


def create_and_save_dataset(klines: List[List], filename: str = None):
    """
    Create dataset structure and save directly to .data file.
    - Each big array contains: [[x0], [y0]] where:
      - x0: 7200 prices as PyTorch tensor (5 days, 1 per minute) - float32 for reduced storage
      - y0: price 1 hour (60 minutes) later as PyTorch tensor - float32 for reduced storage
    - Each big array starts 1 minute later than previous
    - STORAGE OPTIMIZATION: Uses float32 instead of float64 to reduce storage by ~50%
    
    Args:
        klines: List of klines from EODHD API
        filename: Output filename (will be converted to absolute path)
    
    Returns:
        True if successful, False otherwise
    """
    # Default filename derived from symbol if not provided
    if filename is None:
        filename = f"{SYMBOL.lower()}_dataset.data"
    
    # Get absolute path based on script directory to ensure files are saved in correct location
    script_dir = Path(__file__).parent.absolute()
    if not os.path.isabs(filename):
        filename = str(script_dir / filename)
    else:
        filename = os.path.abspath(filename)
    
    if len(klines) < 7200 + 60:
        print(f"Error: Not enough data. Need at least {7200 + 60} klines, got {len(klines)}")
        return False
    
    # SPEED & MEMORY OPTIMIZATION: Use NumPy array for faster processing and less memory
    # Extract close prices (index 4 in kline array) as NumPy array
    prices = np.array([kline[4] for kline in klines], dtype=np.float32)
    
    # Calculate how many windows we can create
    window_size = 7200
    future_offset = 60  # 1 hour = 60 minutes
    
    max_windows = len(prices) - window_size - future_offset + 1
    
    if max_windows <= 0:
        print(f"Error: Not enough data to create even one window.")
        return False
    
    print(f"Creating {max_windows} sliding windows...")
    
    # SPEED & MEMORY OPTIMIZATION: Process in batches with periodic cleanup
    # Batch size: checkpoint every 5000 windows to reduce memory usage and enable recovery
    batch_size = 5000
    import pickle
    all_windows = []
    
    # SPEED OPTIMIZATION: Pre-allocate future price indices to avoid repeated calculations
    future_indices = np.arange(window_size + future_offset - 1, len(prices), dtype=np.int32)
    
    try:
        for i in range(max_windows):
            # SPEED OPTIMIZATION: Use NumPy array slicing (faster than list slicing)
            # Extract 7200 consecutive prices using NumPy view (memory efficient)
            price_slice = prices[i:i + window_size]
            
            # SPEED OPTIMIZATION: Convert NumPy array directly to PyTorch tensor (faster)
            # STORAGE OPTIMIZATION: Use float32 instead of float64 to reduce storage by ~50%
            price_window = torch.from_numpy(price_slice).clone()  # clone() to ensure contiguous memory
            
            # Get price 1 hour (60 minutes) after the last price in window
            future_price_index = future_indices[i]
            
            # Validate future price index (defensive check)
            if future_price_index >= len(prices):
                print(f"ERROR: Future price index {future_price_index} exceeds prices length {len(prices)}")
                return False
            
            # SPEED OPTIMIZATION: Direct NumPy to tensor conversion
            future_price = torch.tensor(prices[future_price_index], dtype=torch.float32)
            
            # Create big array: [[x0], [y0]] format
            # x0: PyTorch tensor with 7200 prices
            # y0: PyTorch tensor with future price
            big_array = [[price_window], [future_price]]
            
            # Add to accumulated windows
            all_windows.append(big_array)
            
            # Progress bar with overwriting
            progress = (i + 1) / max_windows
            bar_length = 50
            filled_length = int(bar_length * progress)
            bar = '█' * filled_length + '░' * (bar_length - filled_length)
            percentage = progress * 100
            print(f'\r  Progress: [{bar}] {i + 1}/{max_windows} ({percentage:.1f}%)', end='', flush=True)
            
            # Save checkpoint when batch size is reached
            if len(all_windows) >= batch_size and (len(all_windows) % batch_size == 0):
                # Move to next line for checkpoint message
                print()  # New line after progress bar
                try:
                    with open(filename, 'wb') as f:
                        pickle.dump(all_windows, f, protocol=4)
                    print(f"  ✓ Checkpoint saved: {len(all_windows)}/{max_windows} windows ({len(all_windows) * 100 / max_windows:.1f}%)")
                    
                    # MEMORY OPTIMIZATION: Force garbage collection after checkpoint
                    gc.collect()
                except Exception as e:
                    print(f"  ⚠ Warning: Failed to save checkpoint at {len(all_windows)} windows: {e}")
                    # Continue creating windows even if checkpoint fails
        
        # Complete the progress bar
        print()  # New line after progress bar
        
        if len(all_windows) == 0:
            print("ERROR: No windows were created!")
            return False
        
        # Final save of all windows
        print(f"Saving {len(all_windows)} windows to final file...")
        try:
            with open(filename, 'wb') as f:
                pickle.dump(all_windows, f, protocol=4)
            print(f"✓ Dataset saved successfully!")
            print(f"  Total windows: {len(all_windows)}")
            if len(all_windows) > 0:
                x0 = all_windows[0][0][0]  # [[x0], [y0]] structure
                y0 = all_windows[0][1][0]
                print(f"  Each window contains: [[x0], [y0]] format")
                print(f"  x0 shape: {x0.shape}, y0 shape: {y0.shape}")
            
            # MEMORY OPTIMIZATION: Clear memory after saving
            del all_windows
            gc.collect()
        except Exception as e:
            print(f"ERROR: Failed to save final file: {e}")
            return False
        
        return True
        
    except Exception as e:
        print(f"Error during dataset creation: {e}")
        return False


def generate_dataset_for_period(start_date: datetime, end_date: datetime):
    """
    Generate dataset for a specific time period.
    
    Args:
        start_date: Start datetime
        end_date: End datetime
    
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "=" * 70)
    print(f"{SYMBOL} Dataset Generator (EODHD API)")
    print("=" * 70)
    print(f"Start Date: {start_date}")
    print(f"End Date: {end_date}")
    print(f"Duration: {end_date - start_date}")
    print("=" * 70)
    
    # Fetch klines
    klines = fetch_forex_klines_eodhd(start_date, end_date)
    
    if not klines:
        print(f"No klines fetched. Skipping.")
        return False
    
    # MEMORY OPTIMIZATION: Clear any intermediate variables
    gc.collect()
    
    # Create and save dataset directly to .data file
    script_dir = Path(__file__).parent.absolute()
    output_file = str(script_dir / f"{SYMBOL.lower()}_dataset.data")
    success = create_and_save_dataset(klines, output_file)
    
    if not success:
        print(f"Dataset creation failed. Skipping.")
        return False
    
    # Verify saved dataset
    print(f"\nVerifying saved dataset for {SYMBOL}...")
    try:
        import pickle
        with open(output_file, 'rb') as f:
            loaded = pickle.load(f)
        print(f"✓ Dataset loaded successfully")
        print(f"  Number of windows: {len(loaded)}")
        if len(loaded) > 0:
            x0 = loaded[0][0][0]  # [[x0], [y0]] structure
            y0 = loaded[0][1][0]
            print(f"  First window structure: [[x0], [y0]]")
            print(f"  x0 type: {type(x0)}, shape: {x0.shape}")
            print(f"  y0 type: {type(y0)}, shape: {y0.shape}")
            print(f"  First window prices range: {float(torch.min(x0)):.5f} - {float(torch.max(x0)):.5f}")
            print(f"  First window future price: {float(y0):.5f}")
    except Exception as e:
        print(f"Error verifying dataset: {e}")
        return False
    
    return True


def main():
    """Main function to generate one dataset."""
    script_dir = Path(__file__).parent.absolute()
    
    # Single dataset: 2025-01-01 to 2025-12-06
    start_date = datetime(2025, 10, 1, 0, 0, 0)
    end_date = datetime(2025, 12, 6, 23, 59, 59)
    
    print("=" * 70)
    print(f"{SYMBOL} Dataset Generator (EODHD API)")
    print("=" * 70)
    print("Generating dataset:")
    print(f"  Period: {start_date} to {end_date}")
    print("=" * 70)
    
    # Generate dataset
    success = generate_dataset_for_period(start_date, end_date)
    
    # Summary
    print("\n" + "=" * 70)
    print("Dataset Generation Summary")
    print("=" * 70)
    status_icon = "✓" if success else "✗"
    print(f"{status_icon} Dataset: {'Success' if success else 'Failed'}")
    print("=" * 70)
    print("Dataset generation complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

