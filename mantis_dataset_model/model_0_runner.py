#!/usr/bin/env python3
"""
Master script to run all 7 model training files in order.
Executes training for: EUR, GBP, CAD, NZD, CHF, XAU, XAG models sequentially.
"""

import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training_log.txt'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# List of model training scripts to run in order
MODEL_SCRIPTS = [
    "mt_1_eur.py",   # EUR/USD model trainer
    "mt_2_gbp.py",   # GBP/USD model trainer
    "mt_3_cad.py",   # CAD/USD model trainer
    "mt_4_nzd.py",   # NZD/USD model trainer
    "mt_5_chf.py",   # CHF/USD model trainer
    "mt_6_xau.py",   # XAU/USD model (Gold) trainer
    "mt_7_xag.py",   # XAG/USD model (Silver) trainer
]

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).parent.absolute()


def run_script(script_name: str) -> bool:
    """
    Run a Python script and return True if successful, False otherwise.
    
    Args:
        script_name: Name of the Python script to run
    
    Returns:
        True if script executed successfully, False otherwise
    """
    script_path = SCRIPT_DIR / script_name
    
    if not script_path.exists():
        logger.error(f"❌ Script not found: {script_path}")
        return False
    
    logger.info("=" * 70)
    logger.info(f"🚀 Starting: {script_name}")
    logger.info("=" * 70)
    
    start_time = time.time()
    
    try:
        # Run the script
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(SCRIPT_DIR),
            check=True,
            capture_output=False,  # Show output in real-time
            text=True
        )
        
        elapsed_time = time.time() - start_time
        hours = int(elapsed_time // 3600)
        minutes = int((elapsed_time % 3600) // 60)
        seconds = int(elapsed_time % 60)
        
        logger.info("=" * 70)
        logger.info(f"✅ Completed: {script_name}")
        logger.info(f"⏱️  Time taken: {hours:02d}:{minutes:02d}:{seconds:02d}")
        logger.info("=" * 70)
        
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed_time = time.time() - start_time
        hours = int(elapsed_time // 3600)
        minutes = int((elapsed_time % 3600) // 60)
        seconds = int(elapsed_time % 60)
        
        logger.error("=" * 70)
        logger.error(f"❌ Failed: {script_name}")
        logger.error(f"⏱️  Time before failure: {hours:02d}:{minutes:02d}:{seconds:02d}")
        logger.error(f"Error code: {e.returncode}")
        logger.error("=" * 70)
        
        return False
        
    except KeyboardInterrupt:
        logger.warning("\n⚠️  Training interrupted by user (Ctrl+C)")
        logger.warning(f"Last completed script: {script_name}")
        return False
        
    except Exception as e:
        elapsed_time = time.time() - start_time
        logger.error("=" * 70)
        logger.error(f"❌ Unexpected error running {script_name}: {e}")
        logger.error("=" * 70)
        return False


def main():
    """Main function to run all model training scripts in order."""
    logger.info("=" * 70)
    logger.info("🎯 Starting Sequential Model Training")
    logger.info("=" * 70)
    logger.info(f"Total models to train: {len(MODEL_SCRIPTS)}")
    logger.info(f"Scripts directory: {SCRIPT_DIR}")
    logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)
    
    overall_start_time = time.time()
    successful_models = []
    failed_models = []
    
    for idx, script in enumerate(MODEL_SCRIPTS, 1):
        logger.info(f"\n📊 Progress: {idx}/{len(MODEL_SCRIPTS)}")
        
        success = run_script(script)
        
        if success:
            successful_models.append(script)
        else:
            failed_models.append(script)
            # Ask user if they want to continue after failure
            logger.warning(f"\n⚠️  Model {script} failed. Do you want to continue?")
            logger.warning("Press Ctrl+C to stop, or wait 5 seconds to continue...")
            try:
                time.sleep(5)  # Give user time to interrupt
            except KeyboardInterrupt:
                logger.warning("\n🛑 Training stopped by user")
                break
    
    # Final summary
    overall_elapsed = time.time() - overall_start_time
    hours = int(overall_elapsed // 3600)
    minutes = int((overall_elapsed % 3600) // 60)
    seconds = int(overall_elapsed % 60)
    
    logger.info("\n" + "=" * 70)
    logger.info("📊 Training Summary")
    logger.info("=" * 70)
    logger.info(f"Total time: {hours:02d}:{minutes:02d}:{seconds:02d}")
    logger.info(f"✅ Successful: {len(successful_models)}/{len(MODEL_SCRIPTS)}")
    logger.info(f"❌ Failed: {len(failed_models)}/{len(MODEL_SCRIPTS)}")
    
    if successful_models:
        logger.info("\n✅ Successfully trained models:")
        for model in successful_models:
            logger.info(f"   - {model}")
    
    if failed_models:
        logger.info("\n❌ Failed models:")
        for model in failed_models:
            logger.info(f"   - {model}")
    
    logger.info("=" * 70)
    logger.info(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)
    
    # Exit with error code if any models failed
    if failed_models:
        sys.exit(1)
    else:
        logger.info("🎉 All models trained successfully!")
        sys.exit(0)


if __name__ == "__main__":
    main()

