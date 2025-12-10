#!/usr/bin/env python3
"""
MANTIS Miner - V2 Payload Implementation
Generates multi-asset embeddings and V2 encrypted payloads.
Based on MINER_GUIDE.md, PAYLOAD_MIGRATION_GUIDE.md, and README.md
"""

import json
import os
import time
import threading
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path

import boto3
import bittensor as bt
from dotenv import load_dotenv

# Import MANTIS modules for proper V2 encryption
import config
from generate_and_encrypt import generate_v2

# Import embedding_utils for prediction-based embeddings
from embedding_utils import generate_embeddings_from_bullish_score_script

# Optional import for prediction monitoring
try:
    from prediction_monitor import get_monitor, monitor_loop
    import asyncio
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False
    get_monitor = None
    monitor_loop = None

# Load environment variables
load_dotenv(override=True)

# Constants
LOCK_TIME_SECONDS = 30
MINING_INTERVAL = 35  # Upload every 35 seconds (reduced from 45 for faster updates)
METRICS_FILE = "miner_metrics.jsonl"  # Performance metrics log file
MAX_CONSECUTIVE_FAILURES = 5  # Max failures before alerting


class MetricsTracker:
    """Track miner performance metrics."""
    
    def __init__(self, log_file: str = METRICS_FILE):
        self.log_file = Path(log_file)
        self.consecutive_failures = 0
    
    def log_cycle(self, cycle_num: int, success: bool, duration: float, embeddings_count: int):
        """Log mining cycle metrics."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "cycle": cycle_num,
            "success": success,
            "duration_seconds": round(duration, 2),
            "embeddings_count": embeddings_count,
        }
        
        try:
            with open(self.log_file, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            print(f"⚠️  Warning: Failed to log metrics: {e}")
        
        if success:
            self.consecutive_failures = 0
        else:
            self.consecutive_failures += 1
            
            if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                print(f"⚠️  WARNING: {self.consecutive_failures} consecutive failures! Check system health.")
    
    def get_stats(self, last_n: int = 100) -> Optional[Dict]:
        """Get statistics from last N cycles."""
        if not self.log_file.exists():
            return None
        
        try:
            cycles = []
            with open(self.log_file, "r") as f:
                for line in f:
                    cycles.append(json.loads(line))
            
            if not cycles:
                return None
            
            recent = cycles[-last_n:] if len(cycles) > last_n else cycles
            
            return {
                "total_cycles": len(recent),
                "success_rate": sum(1 for c in recent if c["success"]) / len(recent) if recent else 0.0,
                "avg_duration": sum(c["duration_seconds"] for c in recent) / len(recent) if recent else 0.0,
                "min_duration": min(c["duration_seconds"] for c in recent) if recent else 0.0,
                "max_duration": max(c["duration_seconds"] for c in recent) if recent else 0.0,
                "consecutive_failures": self.consecutive_failures,
            }
        except Exception as e:
            print(f"⚠️  Warning: Failed to read metrics: {e}")
            return None


# Global metrics tracker
metrics_tracker = MetricsTracker()


def generate_multi_asset_embeddings(hotkey: str = None) -> Dict[str, List[float]]:
    """
    Generate embeddings for ALL challenges defined in config.CHALLENGES.
    
    All embedding calculations are handled by embedding_utils.py which uses
    bullish_score.py with trained LSTM models (ETH, BTC, and 7 forex/commodity pairs).
    
    This function:
    1. Calls embedding_utils.py to generate all embeddings
       - Uses ETH prediction from eth_predictor.py
       - Uses BTC prediction from btc_predictor.py (now included!)
       - Uses 7 forex/commodity predictions from multi_asset_predictor.py
    2. Adds hotkey field as required by validators
    
    Returns:
        Dictionary with structure: {"ETH": [...], "BTCLBFGS": [...], "EURUSD": [...], ..., "hotkey": "<SS58>"}
    
    Raises:
        Exception if embedding_utils.py fails (no fallback)
    """
    print("📊 Generating embeddings using embedding_utils.py with bullish_score.py predictions...")
    print("   Includes: ETH, BTC, and 7 forex/commodity pairs")
    embeddings_dict = generate_embeddings_from_bullish_score_script()
    
    if embeddings_dict is None:
        raise RuntimeError("embedding_utils.py failed to generate embeddings. Check bullish_score.py and dependencies.")
    
    # Add hotkey field (required by validators)
    if hotkey:
        embeddings_dict["hotkey"] = hotkey
    
    # Display summary
    print(f"✅ Generated {len(embeddings_dict)} embeddings from trained models")
    for ticker, emb in embeddings_dict.items():
        if ticker == "hotkey":
            continue
        if isinstance(emb, list):
            if len(emb) == 2:
                print(f"  {ticker}: Binary ({len(emb)}-dim) [PREDICTION], values={[f'{v:.3f}' for v in emb]}")
            elif len(emb) == 17:
                print(f"  {ticker}: LBFGS ({len(emb)}-dim) [PREDICTION], p_sum={sum(emb[:5]):.4f}")
            elif len(emb) == 3:
                print(f"  {ticker}: HITFIRST ({len(emb)}-dim) [PREDICTION], values={[f'{v:.3f}' for v in emb]}")
    
    return embeddings_dict


def create_v2_payload(hotkey: str, file_path: str) -> bool:
    """
    Create V2 encrypted payload with proper structure.
    
    V2 payload structure (matches PAYLOAD_MIGRATION_GUIDE.md):
    - v, round, hk, owner_pk, C, W_owner, W_time, binding, alg
    - Plaintext inside C.ct: {"ETH": [...], ..., "hotkey": "<SS58>"}
    """
    try:
        print(f"Generating V2 payload for hotkey: {hotkey}")
        print(f"Generating embeddings for {len(config.CHALLENGES)} challenges:")
        
        # Generate embeddings for all challenges (returns dict with ticker keys + hotkey)
        embeddings_dict = generate_multi_asset_embeddings(hotkey=hotkey)
        
        # Display embeddings structure
        print(f"\n📊 Embeddings in payload:")
        print(f"   Total keys: {len(embeddings_dict)}")
        print(f"   Tickers: {[k for k in embeddings_dict.keys() if k != 'hotkey']}")
        print(f"   Hotkey field: {embeddings_dict.get('hotkey', 'MISSING')}")
        print(f"\n   Embedding values:")
        for ticker, emb in embeddings_dict.items():
            if ticker == "hotkey":
                print(f"     {ticker}: {emb}")
            else:
                if isinstance(emb, list) and len(emb) > 0:
                    if len(emb) <= 5:
                        # Show all values for small embeddings
                        print(f"     {ticker}: {[f'{v:.4f}' for v in emb]}")
                    else:
                        # Show first few and last few for large embeddings (LBFGS)
                        print(f"     {ticker}: [{', '.join([f'{v:.4f}' for v in emb[:3]])} ... {', '.join([f'{v:.4f}' for v in emb[-3:]])}] (len={len(emb)})")
                else:
                    print(f"     {ticker}: {emb}")
        
        # Convert to JSON string for payload_text (matching PAYLOAD_MIGRATION_GUIDE.md structure)
        payload_text = json.dumps(embeddings_dict, ensure_ascii=False, separators=(",", ":"))
        print(f"\n   Payload text size: {len(payload_text)} bytes")
        
        # Generate V2 encrypted payload using MANTIS's generate_v2
        # This function uses Drand API for timelock encryption
        print(f"\n🔐 [Drand Integration] Generating V2 payload with timelock encryption")
        print(f"   Drand API: {config.DRAND_API}, Beacon: {config.DRAND_BEACON_ID}, Lock: {LOCK_TIME_SECONDS}s")
        
        payload = generate_v2(
            hotkey=hotkey,
            lock_seconds=LOCK_TIME_SECONDS,
            owner_pk_hex=config.OWNER_HPKE_PUBLIC_KEY_HEX,
            payload_text=payload_text,
            embeddings=[],  # Empty since we're using payload_text
        )
        
        print(f"✅ V2 payload generated: v={payload['v']}, round={payload['round']}, alg={payload['alg']}")
        
        # Save to file
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        
        print(f"✅ Payload saved to: {file_path}")
        return True
        
    except Exception as e:
        print(f"❌ Error creating V2 payload: {e}")
        import traceback
        traceback.print_exc()
        return False


def upload_to_r2(bucket_name: str, object_key: str, file_path: str) -> bool:
    """Upload payload file to R2 bucket"""
    try:
        account_id = os.environ.get('R2_ACCOUNT_ID')
        access_key = os.environ.get('R2_WRITE_ACCESS_KEY_ID')
        secret_key = os.environ.get('R2_WRITE_SECRET_ACCESS_KEY')
        
        if not all([account_id, access_key, secret_key]):
            print("❌ Missing R2 credentials in environment variables")
            return False
        
        s3 = boto3.client(
            "s3",
            endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name="auto",
        )
        
        s3.upload_file(file_path, bucket_name, object_key)
        print(f"✅ Uploaded to R2: s3://{bucket_name}/{object_key}")
        return True
    except Exception as e:
        print(f"❌ Error uploading to R2: {e}")
        return False


def commit_url_to_subnet(wallet_name: str, hotkey_name: str, r2_public_hash: str, hotkey: str) -> bool:
    """
    Commit the R2 URL to the subnet (run once).
    
    According to PAYLOAD_MIGRATION_GUIDE.md:
    - URL must point to Cloudflare R2 (*.r2.dev or *.r2.cloudflarestorage.com)
    - Object key must be exactly your hotkey (no directories)
    """
    try:
        print(f"\n📝 Committing URL to subnet (network: finney, netuid: {config.NETUID})...")
        
        wallet = bt.wallet(name=wallet_name, hotkey=hotkey_name)
        subtensor = bt.subtensor(network="finney")  # Use "mainnet" for production
        
        r2_public_url = f"https://pub-{r2_public_hash}.r2.dev/{hotkey}"
        subtensor.commit(wallet=wallet, netuid=config.NETUID, data=r2_public_url)
        print(f"✅ Successfully committed URL to subnet: {r2_public_url}")
        return True
    except Exception as e:
        print(f"❌ Error committing URL to subnet: {e}")
        import traceback
        traceback.print_exc()
        return False


def mining_cycle(
    hotkey: str,
    wallet_name: str,
    hotkey_name: str,
    r2_public_hash: str,
    bucket_name: str,
    object_key: str,
    file_path: str,
    cycle_num: int = 1,
    commit_url: bool = True
) -> bool:
    """
    Complete mining cycle with V2 payload format and performance tracking.
    
    Steps (from MINER_GUIDE.md):
    1. Generate multi-asset embeddings (Step 1)
    2. Create V2 encrypted payload (Step 2)
    3. Upload to R2 bucket (Step 3)
    4. Commit URL to subnet (Step 5 - only once if commit_url=True)
    """
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{'='*60}")
    print(f"Mining Cycle #{cycle_num} | {timestamp}")
    print(f"Wallet: {wallet_name} ({hotkey_name})")
    print(f"{'='*60}")
    
    embeddings_count = 0
    success = False
    
    try:
        # Step 1 & 2: Generate embeddings and create V2 payload
        if not create_v2_payload(hotkey, file_path):
            print("❌ Failed to create V2 payload")
            raise Exception("Failed to create V2 payload")
        
        # Count embeddings (read from file to get accurate count)
        try:
            with open(file_path, 'r') as f:
                payload = json.load(f)
                # Estimate embeddings count from payload structure
                # This is approximate but useful for monitoring
                embeddings_count = len(config.CHALLENGES)
        except:
            embeddings_count = len(config.CHALLENGES)  # Fallback
        
        # Step 3: Upload to R2
        if not upload_to_r2(bucket_name, object_key, file_path):
            print("❌ Failed to upload to R2")
            raise Exception("Failed to upload to R2")

        # Step 5: Commit URL to subnet (only if requested - usually done once)
        if commit_url:
            commit_success = commit_url_to_subnet(wallet_name, hotkey_name, r2_public_hash, hotkey)
            if not commit_success:
                print("⚠️  Warning: Failed to commit URL to subnet (continuing anyway)")
        
        success = True
        duration = time.time() - start_time
        print(f"✅ Mining cycle #{cycle_num} completed in {duration:.2f}s!")
        
        # Log metrics
        metrics_tracker.log_cycle(cycle_num, True, duration, embeddings_count)
        
        # Print performance stats every 10 cycles
        if cycle_num % 10 == 0:
            stats = metrics_tracker.get_stats(last_n=50)
            if stats:
                print(f"\n📊 Performance Stats (last 50 cycles):")
                print(f"   Success Rate: {stats['success_rate']*100:.1f}%")
                print(f"   Avg Duration: {stats['avg_duration']:.2f}s")
                print(f"   Min/Max: {stats['min_duration']:.2f}s / {stats['max_duration']:.2f}s")
        
        return True
        
    except Exception as e:
        duration = time.time() - start_time
        print(f"❌ Mining cycle #{cycle_num} failed after {duration:.2f}s: {e}")
        
        # Log failure
        metrics_tracker.log_cycle(cycle_num, False, duration, embeddings_count)
        
        return False


def check_configuration(hotkey: str, wallet_name: str, hotkey_name: str, r2_public_hash: str) -> bool:
    """Check if all required configuration is set."""
    print(f"--- Configuration Check for {wallet_name} ({hotkey_name}) ---")
    
    # Check environment variables
    required_env_vars = ['R2_ACCOUNT_ID', 'R2_WRITE_ACCESS_KEY_ID', 'R2_WRITE_SECRET_ACCESS_KEY']
    missing_vars = [var for var in required_env_vars if not os.environ.get(var)]
    
    if missing_vars:
        print(f"❌ Missing required environment variables: {missing_vars}")
        print("Please set them in your .env file")
        return False
    
    # Check configuration values
    config_issues = []
    
    if not hotkey or len(hotkey) < 10:
        config_issues.append("HOTKEY appears to be invalid or too short")
    
    if not wallet_name or len(wallet_name) < 1:
        config_issues.append("WALLET_NAME appears to be invalid")
    
    if not hotkey_name or len(hotkey_name) < 1:
        config_issues.append("HOTKEY_NAME appears to be invalid")
    
    if not r2_public_hash or len(r2_public_hash) < 10:
        config_issues.append("R2_PUBLIC_HASH appears to be invalid or too short")
    
    if config_issues:
        print("❌ Configuration issues found:")
        for issue in config_issues:
            print(f"   - {issue}")
        return False
    
    print(f"✅ Configuration looks good for {wallet_name}!")
    return True


def load_miner_data(filepath: str = "hotkeydata.json") -> Optional[Dict]:
    """Load single miner configuration from JSON file."""
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        print(f"❌ File not found: {filepath}")
        return None
    except json.JSONDecodeError as e:
        print(f"❌ Invalid JSON in {filepath}: {e}")
        return None


def main():
    """Main function - Single Miner with continuous loop"""
    print("=" * 60)
    print("MANTIS Miner - V2 Payload Generator")
    print(f"Upload interval: {MINING_INTERVAL} seconds")
    print("=" * 60)
    
    # Load miner data from hotkeydata.json
    miner = load_miner_data("hotkeydata.json")
    
    if not miner:
        print("❌ No miner data found. Please create hotkeydata.json")
        print("\nExample format:")
        print(json.dumps({
            "hotkey": "5G...(ss58_address)",
            "wallet_name": "your_wallet",
            "hotkey_name": "your_hotkey",
            "r2_public_hash": "your_r2_hash",
            "bucket_name": "your_bucket",
            "object_key": "5G...(same_as_hotkey)",
            "commit_url_once": True  # Set to True for first run to commit URL
        }, indent=2))
        return
    
    # Extract miner configuration
    HOTKEY = miner.get('hotkey', '')
    WALLET_NAME = miner.get('wallet_name', '')
    HOTKEY_NAME = miner.get('hotkey_name', '')
    R2_PUBLIC_HASH = miner.get('r2_public_hash', '')
    bucket_name = miner.get('bucket_name', '')
    object_key = miner.get('object_key', HOTKEY)
    file_path = object_key
    # Default to True if not specified - commit URL on first cycle
    commit_url_once = miner.get('commit_url_once', True)
    
    print(f"Wallet: {WALLET_NAME}")
    print(f"Hotkey: {HOTKEY_NAME}")
    print(f"Address: {HOTKEY}")
    print(f"Bucket: {bucket_name}")
    print(f"Object Key: {object_key}")
    
    # Check configuration
    if not check_configuration(HOTKEY, WALLET_NAME, HOTKEY_NAME, R2_PUBLIC_HASH):
        print("❌ Configuration check failed!")
        return
    
    # Start prediction monitoring in background (if available)
    monitor_thread = None
    if MONITORING_AVAILABLE:
        try:
            monitor = get_monitor()
            monitor.load_results()
            
            # Start monitoring loop in background thread
            def run_monitor():
                try:
                    # Create new event loop for this thread to avoid conflicts
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(monitor_loop(interval_seconds=300))  # Evaluate every 5 minutes
                except Exception as e:
                    print(f"⚠️  Warning: Monitoring loop error: {e}")
                finally:
                    try:
                        loop.close()
                    except:
                        pass
            
            monitor_thread = threading.Thread(target=run_monitor, daemon=True)
            monitor_thread.start()
            print("✅ Prediction monitoring started (evaluates predictions every 5 minutes)")
        except Exception as e:
            print(f"⚠️  Warning: Failed to start monitoring: {e}")
    
    # Continuous mining loop
    cycle_num = 0
    print(f"\n🔄 Starting continuous mining loop (every {MINING_INTERVAL}s)")
    print("Press Ctrl+C to stop\n")
    
    try:
        while True:
            cycle_num += 1
            
            # Run mining cycle
            # commit_url=True only on first cycle if commit_url_once is True
            should_commit = commit_url_once and cycle_num == 1
            if should_commit:
                print(f"📝 Will commit URL to subnet on cycle #{cycle_num}")
            
            success = mining_cycle(
                HOTKEY, WALLET_NAME, HOTKEY_NAME, R2_PUBLIC_HASH,
                bucket_name, object_key, file_path, cycle_num,
                commit_url=should_commit
            )
            
            # After first commit, set commit_url_once to False to prevent re-committing
            if should_commit and success:
                commit_url_once = False
                print("✅ URL committed. Will not commit again in future cycles.")
            
            if success:
                print(f"✅ Cycle #{cycle_num} done. Next upload in {MINING_INTERVAL}s...")
            else:
                print(f"❌ Cycle #{cycle_num} failed. Retrying in {MINING_INTERVAL}s...")
            
            # Wait for next cycle
            time.sleep(MINING_INTERVAL)
            
    except KeyboardInterrupt:
        print("\n\n" + "=" * 60)
        print(f"🛑 Miner stopped after {cycle_num} cycles")
        
        # Print prediction accuracy summary if monitoring is available
        if MONITORING_AVAILABLE:
            try:
                monitor = get_monitor()
                monitor.print_summary(last_n=100)
            except Exception as e:
                print(f"⚠️  Warning: Failed to print monitoring summary: {e}")
        
        print("=" * 60)


if __name__ == "__main__":
    main()

