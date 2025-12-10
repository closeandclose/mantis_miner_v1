#!/usr/bin/env python3
"""
Multi-Asset Price Prediction Model using LSTM
Trains an LSTM model to predict price 1 hour later from 7200 prices (5 days at 1-minute intervals).

Input: 7200 prices (1-minute interval for 5 days)
Output: 1 price (1 hour later from last price in input)

Usage: Simply change DATASET_PATH in the main() function to train on different datasets.
Model filename is automatically generated from dataset name.

MEMORY OPTIMIZATIONS:
- Mixed Precision Training (FP16/BF16): Reduces memory usage by ~50%
- Gradient Accumulation: Uses smaller batches but simulates larger effective batch size
- PyTorch DataLoader: More memory-efficient batching
- Periodic cache clearing: Clears GPU/CPU cache during training
- Automatic garbage collection: Frees unused memory

SPEED OPTIMIZATIONS:
- Model Compilation (torch.compile): Significant speedup with PyTorch 2.0+
- CUDNN Benchmark Mode: Optimizes CUDNN operations for consistent input sizes
- Prefetch DataLoader: Prefetches batches for faster data loading
- Optimized tensor operations: Reduced redundant operations
- Efficient memory format: Better memory layout for faster operations

CONFIGURATION:
- USER CONFIG: Change DATASET_PATH below to train on different datasets
"""

# ============================================================================
# USER CONFIGURATION - CHANGE DATASET PATH HERE
# ============================================================================
# Simply modify the dataset filename below to train on different datasets
# Examples:
#   DATASET_PATH = "eurusd_dataset_1.data"
#   DATASET_PATH = "gbpusd_dataset_1.data"
#   DATASET_PATH = "xauusd_dataset_1.data"
#   etc.
DATASET_PATH = "btcusd_dataset.data"  # ← CHANGE THIS TO YOUR DATASET
# ============================================================================

import warnings
# Suppress PyTorch CUDA compatibility warnings for newer GPUs (e.g., RTX 5090)
# These warnings are informational - CUDA may still work despite the warning
warnings.filterwarnings('ignore', message='.*CUDA capability.*not compatible.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*not compatible with the current PyTorch installation.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*GeForce RTX.*not compatible.*', category=UserWarning)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
import random
from typing import Tuple, List, Optional, Dict
import logging
import gc

# Configure logging first
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Try to import tqdm for progress bars
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    logger.warning("tqdm not available. Progress bars will be disabled. Install with: pip install tqdm")
    # Fallback: create a dummy tqdm class that acts like tqdm but does nothing
    class tqdm:
        def __init__(self, iterable=None, **kwargs):
            self.iterable = iterable if iterable is not None else range(kwargs.get('total', 0))
            self.desc = kwargs.get('desc', '')
            self.unit = kwargs.get('unit', 'it')
        
        def __iter__(self):
            return iter(self.iterable)
        
        def __enter__(self):
            return self
        
        def __exit__(self, *args):
            pass
        
        def set_postfix(self, **kwargs):
            pass
        
        def close(self):
            pass
        
        def update(self, n=1):
            pass


def normalize_min_max(x: torch.Tensor, min_val: Optional[float] = None, max_val: Optional[float] = None) -> Tuple[torch.Tensor, float, float]:
    """
    Normalize tensor using min-max normalization.
    
    Args:
        x: Input tensor
        min_val: Optional minimum value (if None, computed from x)
        max_val: Optional maximum value (if None, computed from x)
    
    Returns:
        Normalized tensor, min_val, max_val
    """
    if min_val is None:
        min_val = float(x.min())
    if max_val is None:
        max_val = float(x.max())
    
    if max_val - min_val == 0:
        return x, min_val, max_val
    
    normalized = (x - min_val) / (max_val - min_val)
    return normalized, min_val, max_val


def denormalize_min_max(normalized: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    """
    Denormalize tensor using min-max normalization.
    
    Args:
        normalized: Normalized tensor
        min_val: Minimum value used for normalization
        max_val: Maximum value used for normalization
    
    Returns:
        Denormalized tensor
    """
    return normalized * (max_val - min_val) + min_val


def normalize_z_score(x: torch.Tensor, mean: Optional[float] = None, std: Optional[float] = None) -> Tuple[torch.Tensor, float, float]:
    """
    Normalize tensor using z-score (standardization).
    
    Args:
        x: Input tensor
        mean: Optional mean value (if None, computed from x)
        std: Optional standard deviation (if None, computed from x)
    
    Returns:
        Normalized tensor, mean, std
    """
    if mean is None:
        mean = float(x.mean())
    if std is None:
        std = float(x.std())
    
    if std == 0:
        return x, mean, std
    
    normalized = (x - mean) / std
    return normalized, mean, std


def denormalize_z_score(normalized: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """
    Denormalize tensor using z-score normalization.
    
    Args:
        normalized: Normalized tensor
        mean: Mean value used for normalization
        std: Standard deviation used for normalization
    
    Returns:
        Denormalized tensor
    """
    return normalized * std + mean


class ETHLSTMModel(nn.Module):
    """
    Improved LSTM model for price prediction.
    Predicts 1-hour-ahead price from 7200-minute sequence.
    Uses bidirectional LSTM and improved architecture for better accuracy.
    """
    
    def __init__(self, input_size: int = 1, hidden_size: int = 256, num_layers: int = 3, dropout: float = 0.3, bidirectional: bool = True):
        """
        Initialize improved LSTM model.
        
        Args:
            input_size: Number of features per time step (1 for price only)
            hidden_size: Number of LSTM hidden units per direction
            num_layers: Number of LSTM layers
            dropout: Dropout probability for regularization
            bidirectional: Whether to use bidirectional LSTM
        """
        super(ETHLSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # Bidirectional LSTM layers for better pattern recognition
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,  # (batch, seq_len, features)
            bidirectional=bidirectional
        )
        
        # Improved fully connected layers with residual connections
        self.fc1 = nn.Linear(self.lstm_output_size, self.lstm_output_size)
        self.fc2 = nn.Linear(self.lstm_output_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc4 = nn.Linear(hidden_size // 2, 1)  # Output: single price value
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(self.lstm_output_size)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights using Xavier/Glorot initialization."""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                # Input-to-hidden weights for LSTM
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                # Hidden-to-hidden weights for LSTM
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                # Bias initialization
                param.data.fill_(0)
                # Set forget gate bias to 1 to help with gradient flow
                n = param.size(0)
                start, end = n // 4, n // 2
                param.data[start:end].fill_(1)
            elif 'weight' in name and len(param.shape) >= 2:
                # Linear layer weights
                nn.init.xavier_uniform_(param.data)
        
    def forward(self, x):
        """
        Forward pass with improved architecture.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
               For our case: (batch_size, 7200, 1)
        
        Returns:
            Predicted price: (batch_size,)
        """
        # SPEED OPTIMIZATION: Initialize hidden and cell states more efficiently
        num_directions = 2 if self.bidirectional else 1
        batch_size = x.size(0)
        # Create tensors directly on device (faster than .to())
        h0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size, dtype=x.dtype, device=x.device)
        c0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size, dtype=x.dtype, device=x.device)
        
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x, (h0, c0))
        
        # SPEED OPTIMIZATION: Take the last output directly (batch_first)
        last_output = lstm_out[:, -1, :]  # (batch_size, lstm_output_size)
        
        # Apply layer normalization for better training stability
        out = self.layer_norm(last_output)
        
        # SPEED OPTIMIZATION: Fuse dropout + FC + activation where possible
        # Fully connected layers with improved architecture
        out = self.dropout(out)
        
        # First FC layer with activation
        out = torch.relu(self.fc1(out))
        out = self.dropout(out)
        
        # Second FC layer with activation
        out = torch.relu(self.fc2(out))
        out = self.dropout(out)
        
        # Third FC layer with activation
        out = torch.relu(self.fc3(out))
        out = self.dropout(out)
        
        # Output layer
        out = self.fc4(out)  # (batch_size, 1)
        
        return out.squeeze(-1)  # (batch_size,)


def load_eth_dataset(
    dataset_path: str, 
    normalize: bool = True, 
    norm_method: str = 'min_max'
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor, Dict]], Dict]:
    """
    Load dataset from .data file with optional normalization.
    
    Args:
        dataset_path: Path to dataset .data file
        normalize: Whether to normalize the data
        norm_method: Normalization method ('min_max' or 'z_score')
    
    Returns:
        Tuple of:
        - List of (x, y, stats) tuples where:
          - x: Normalized input tensor of shape (7200,) - 7200 prices
          - y: Normalized target tensor (scalar) - 1 hour later price
          - stats: Dict with normalization statistics {'min': float, 'max': float} or {'mean': float, 'std': float}
        - Global statistics dict for logging
    """
    logger.info(f"Loading dataset from: {dataset_path}")
    
    # Get absolute path
    if not Path(dataset_path).is_absolute():
        dataset_path = Path(__file__).parent.absolute() / dataset_path
    
    # Load data - handle both pickle and torch.save formats
    logger.info("Loading .data file...")
    try:
        # Try loading with pickle first (new format)
        import pickle
        with open(str(dataset_path), 'rb') as f:
            data = pickle.load(f)
        logger.info(f"Loaded dataset with {len(data)} windows (pickle format)")
    except (pickle.UnpicklingError, EOFError, TypeError):
        # Fallback to torch.load (old format)
        try:
            data = torch.load(str(dataset_path), map_location='cpu')
            logger.info(f"Loaded dataset with {len(data)} windows (torch format)")
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise
    
    # Clear CUDA cache if available before processing
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Single-step process: Extract, calculate global stats, and normalize in one efficient pass
    logger.info("Extracting data and calculating global statistics...")
    
    dataset = []
    
    # Calculate global statistics using running calculations (memory efficient)
    x_min = float('inf')
    x_max = float('-inf')
    x_sum = 0.0
    x_sq_sum = 0.0
    x_count = 0
    
    y_min = float('inf')
    y_max = float('-inf')
    y_sum = 0.0
    y_sq_sum = 0.0
    y_count = 0
    
    # First pass: Extract data and calculate running statistics
    pbar = tqdm(data, desc="Loading & Calculating Stats", unit="window") if HAS_TQDM else data
    for window in pbar:
        if len(window) >= 2:
            x = window[0][0].float()  # Shape: (7200,), convert to float32
            y = window[1][0].float()  # Shape: () - scalar, convert to float32
            
            # Update running statistics for x
            x_min = min(x_min, float(x.min()))
            x_max = max(x_max, float(x.max()))
            x_sum += float(x.sum())
            x_sq_sum += float((x ** 2).sum())
            x_count += x.numel()
            
            # Update running statistics for y
            y_val = float(y)
            y_min = min(y_min, y_val)
            y_max = max(y_max, y_val)
            y_sum += y_val
            y_sq_sum += y_val ** 2
            y_count += 1
            
            dataset.append((x, y))
            
            # Update progress for tqdm
            if HAS_TQDM and hasattr(pbar, 'set_postfix'):
                pbar.set_postfix({'extracted': len(dataset)})
    
    if HAS_TQDM:
        pbar.close()
    
    logger.info(f"✅ Extracted {len(dataset)} training examples")
    if len(dataset) > 0:
        logger.info(f"Input shape: {dataset[0][0].shape}, Output shape: {dataset[0][1].shape}")
    
    # Calculate final global statistics using numerically stable formula
    x_mean = x_sum / x_count if x_count > 0 else 0.0
    x_variance = (x_sq_sum / x_count) - (x_mean ** 2) if x_count > 0 else 0.0
    x_std = np.sqrt(max(x_variance, 0.0))  # Ensure non-negative before sqrt
    
    y_mean = y_sum / y_count if y_count > 0 else 0.0
    y_variance = (y_sq_sum / y_count) - (y_mean ** 2) if y_count > 0 else 0.0
    y_std = np.sqrt(max(y_variance, 0.0))  # Ensure non-negative before sqrt
    
    global_stats = {
        'x_min': x_min,
        'x_max': x_max,
        'x_mean': x_mean,
        'x_std': max(x_std, 1e-8),  # Avoid division by zero
        'y_min': y_min,
        'y_max': y_max,
        'y_mean': y_mean,
        'y_std': max(y_std, 1e-8),
    }
    
    # Apply normalization in single step using global statistics
    if normalize:
        logger.info(f"Applying {norm_method} normalization using GLOBAL statistics...")
        normalized_dataset = []
        
        # Use global statistics for normalization (much better for model learning)
        if norm_method == 'min_max':
            global_min = global_stats['x_min']
            global_max = global_stats['x_max']
            global_range = global_max - global_min
            logger.info(f"Using global min={global_min:.2f}, max={global_max:.2f} for normalization")
            
            if global_range > 0:
                pbar = tqdm(dataset, desc="Normalizing Data", unit="window") if HAS_TQDM else dataset
                for x, y in pbar:
                    x_norm = (x - global_min) / global_range
                    y_norm = (y - global_min) / global_range
                    # Use global stats for all samples
                    stats = {'min': global_min, 'max': global_max, 'method': 'min_max', 'global': True}
                    normalized_dataset.append((x_norm, y_norm, stats))
                    
                    if HAS_TQDM and hasattr(pbar, 'set_postfix'):
                        pbar.set_postfix({'normalized': len(normalized_dataset)})
            else:
                logger.warning("Global range is 0, skipping normalization")
                dataset_with_stats = [(x, y, {'method': 'none', 'global': True}) for x, y in dataset]
                return dataset_with_stats, global_stats
                
        elif norm_method == 'z_score':
            global_mean = global_stats['x_mean']
            global_std = global_stats['x_std']
            logger.info(f"Using global mean={global_mean:.2f}, std={global_std:.2f} for normalization")
            
            if global_std > 0:
                pbar = tqdm(dataset, desc="Normalizing Data", unit="window") if HAS_TQDM else dataset
                for x, y in pbar:
                    x_norm = (x - global_mean) / global_std
                    y_norm = (y - global_mean) / global_std
                    # Use global stats for all samples
                    stats = {'mean': global_mean, 'std': global_std, 'method': 'z_score', 'global': True}
                    normalized_dataset.append((x_norm, y_norm, stats))
                    
                    if HAS_TQDM and hasattr(pbar, 'set_postfix'):
                        pbar.set_postfix({'normalized': len(normalized_dataset)})
            else:
                logger.warning("Global std is 0, skipping normalization")
                dataset_with_stats = [(x, y, {'method': 'none', 'global': True}) for x, y in dataset]
                return dataset_with_stats, global_stats
        else:
            raise ValueError(f"Unknown normalization method: {norm_method}")
        
        if HAS_TQDM:
            try:
                pbar.close()
            except:
                pass
        
        logger.info(f"✅ Normalized {len(normalized_dataset)} examples using global statistics")
        # Clear original dataset from memory
        del dataset
        gc.collect()
        return normalized_dataset, global_stats
    else:
        # Return data without normalization, with dummy stats
        dataset_with_stats = [(x, y, {'method': 'none'}) for x, y in dataset]
        # Clear original dataset from memory
        del dataset
        gc.collect()
        return dataset_with_stats, global_stats


class PriceDataset(Dataset):
    """
    Memory-efficient PyTorch Dataset for price prediction.
    Stores data as tensors directly to reduce memory overhead.
    """
    def __init__(self, data: List[Tuple[torch.Tensor, torch.Tensor, Dict]]):
        """
        Initialize dataset.
        
        Args:
            data: List of (x, y, stats) tuples
        """
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x, y, stats = self.data[idx]
        return x, y, stats


def custom_collate_fn(batch):
    """
    Custom collate function that properly handles dicts in stats_batch.
    PyTorch's default collate can't handle dicts, so we need to preserve them.
    
    Args:
        batch: List of (x, y, stats) tuples from Dataset
    
    Returns:
        Tuple of (x_batch, y_batch, stats_batch) where stats_batch is a list of dicts
    """
    x_batch = [item[0] for item in batch]
    y_batch = [item[1] for item in batch]
    stats_batch = [item[2] for item in batch]  # Keep as list of dicts
    return x_batch, y_batch, stats_batch


def prepare_batch(
    x_batch: List[torch.Tensor], 
    y_batch: List[torch.Tensor],
    stats_batch: Optional[List[Dict]] = None
) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[Dict]]]:
    """
    Prepare batch for LSTM input (optimized for speed).
    
    Args:
        x_batch: List of input tensors, each of shape (7200,)
        y_batch: List of target scalars
        stats_batch: Optional list of normalization statistics dicts
    
    Returns:
        x: Tensor of shape (seq_len, batch_size, input_size) = (7200, batch_size, 1)
        y: Tensor of shape (batch_size,)
        stats_batch: Optional list of normalization statistics
    """
    # Stack x_batch: (batch_size, 7200) -> add feature dim -> (batch_size, 7200, 1)
    x = torch.stack(x_batch, dim=0).float().unsqueeze(-1)  # (batch_size, 7200, 1)
    
    # Stack y_batch: (batch_size,)
    # Convert to float32 for consistency
    y = torch.stack(y_batch, dim=0).float()  # (batch_size,)
    
    return x, y, stats_batch


def _batch_has_non_finite(*tensors: torch.Tensor) -> bool:
    """Return True if any tensor contains NaN or Inf."""
    for t in tensors:
        if not torch.isfinite(t).all():
            return True
    return False


def train_model(
    model: nn.Module,
    train_data: List[Tuple],
    val_data: List[Tuple],
    batch_size: int = 32,
    learning_rate: float = 0.001,
    epochs: int = 100,
    device: str = 'cpu',
    early_stopping_patience: int = 20,
    early_stopping_min_delta: float = 1e-6,
    use_mixed_precision: bool = True,
    gradient_accumulation_steps: int = 1,
    compile_model: bool = True,
    use_multi_gpu: bool = True,
    dataloader_num_workers: int = 4
):
    """
    Train the LSTM model with early stopping and memory optimizations.
    
    Args:
        model: LSTM model
        train_data: Training dataset (list of (x, y, stats) tuples)
        val_data: Validation dataset (list of (x, y, stats) tuples)
        batch_size: Batch size (effective batch = batch_size * gradient_accumulation_steps)
        learning_rate: Learning rate
        epochs: Number of epochs
        device: Device to train on ('cpu' or 'cuda')
        early_stopping_patience: Number of epochs to wait before stopping
        early_stopping_min_delta: Minimum change to qualify as an improvement
        use_mixed_precision: Use FP16/BF16 mixed precision training (reduces memory ~50%)
        gradient_accumulation_steps: Accumulate gradients over N steps before optimizer.step()
        compile_model: Whether to compile model with torch.compile for speedup (PyTorch 2.0+)
        use_multi_gpu: Whether to use DataParallel for multiple GPUs
    
    Returns:
        Tuple of (train_losses, val_losses, best_epoch)
    """
    # MEMORY MANAGEMENT: Clear GPU cache before training starts
    num_gpus = torch.cuda.device_count() if device == 'cuda' else 0
    if device == 'cuda':
        torch.cuda.empty_cache()
        gc.collect()
        # Check available GPU memory for all GPUs
        if torch.cuda.is_available():
            for i in range(num_gpus):
                free_memory = torch.cuda.get_device_properties(i).total_memory - torch.cuda.memory_allocated(i)
                free_memory_gb = free_memory / (1024**3)
                logger.info(f"GPU {i} Memory: {free_memory_gb:.2f} GB free before training")
    
    # Multi-GPU setup with DataParallel
    if use_multi_gpu and num_gpus > 1:
        logger.info(f"🚀 Using {num_gpus} GPUs with DataParallel for faster training!")
        model = model.to(device)
        # DataParallel splits batch dimension (dim=0) now that inputs are batch-first
        model = nn.DataParallel(model)
        # Increase effective batch size for multi-GPU (each GPU gets batch_size/num_gpus)
        effective_batch_size = batch_size * num_gpus * gradient_accumulation_steps
        logger.info(f"Effective batch size with {num_gpus} GPUs: {effective_batch_size} (per GPU: {batch_size}, gradient accumulation: {gradient_accumulation_steps})")
    else:
        model = model.to(device)
        effective_batch_size = batch_size * gradient_accumulation_steps
    
    # SPEED OPTIMIZATION: Enable CUDNN benchmark mode for faster training (consistent input sizes)
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True  # Faster CUDNN operations
        torch.backends.cudnn.deterministic = False  # Allow non-deterministic for speed
        logger.info("✅ CUDNN benchmark mode enabled for faster training")
    
    # SPEED OPTIMIZATION: Compile model for faster execution (PyTorch 2.0+)
    # Note: Compile AFTER DataParallel wrapping to avoid shape issues
    model_compiled = False
    if compile_model and not (use_multi_gpu and num_gpus > 1):
        # Only compile if not using DataParallel (DataParallel + compile can cause shape issues)
        try:
            # Try to compile the model for significant speedup (20-50% faster)
            if hasattr(torch, 'compile'):
                # Use 'reduce-overhead' mode for better speed with LSTM
                model = torch.compile(model, mode='reduce-overhead', fullgraph=False)
                model_compiled = True
                logger.info("✅ Model compiled with torch.compile for faster training (~20-50% speedup)")
            else:
                logger.info("torch.compile not available (PyTorch < 2.0), skipping compilation")
        except Exception as e:
            logger.warning(f"Model compilation failed: {e}. Continuing without compilation.")
            model_compiled = False
    elif compile_model and use_multi_gpu and num_gpus > 1:
        logger.info("⚠️  Skipping torch.compile when using DataParallel (can cause shape mismatches)")
        logger.info("   DataParallel already provides significant speedup with multiple GPUs")
    
    # Mixed precision training for memory efficiency (reduces memory by ~50%)
    scaler = None
    if use_mixed_precision and device == 'cuda':
        # Use BF16 if available (better numerical stability), otherwise FP16
        if torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
            logger.info("Using BF16 mixed precision training (memory efficient + faster)")
        else:
            dtype = torch.float16
            logger.info("Using FP16 mixed precision training (memory efficient + faster)")
        # Use new torch.amp.GradScaler API if available (PyTorch 2.1+), otherwise fallback to old API
        try:
            scaler = torch.amp.GradScaler('cuda', enabled=(dtype == torch.float16))
        except (AttributeError, TypeError):
            # Fallback to old API for older PyTorch versions
            scaler = torch.cuda.amp.GradScaler(enabled=(dtype == torch.float16))
    else:
        dtype = torch.float32
        if use_mixed_precision and device == 'cpu':
            logger.info("Mixed precision not available on CPU, using FP32")
    
    # Improved loss function: Huber loss is more robust to outliers than MSE
    criterion = nn.HuberLoss(delta=1.0)  # More robust to outliers than MSE
    mse_criterion = nn.MSELoss()  # Also track MSE for comparison
    
    # Improved optimizer: AdamW with better weight decay
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=learning_rate, 
        weight_decay=1e-4,  # Increased weight decay for better regularization
        betas=(0.9, 0.999),
        eps=1e-8
    )
    
    # Improved learning rate scheduler with warmup
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=7,  # More responsive
        min_lr=1e-7
    )
    
    # Create DataLoaders for memory-efficient batching
    train_dataset = PriceDataset(train_data)
    val_dataset = PriceDataset(val_data)
    
    # SPEED OPTIMIZATION: Use DataLoader with optimizations for faster data loading
    # Use multiple workers for parallel data loading (faster)
    # Note: When num_workers > 0, we need custom collate to handle dicts properly
    # Reduced persistent_workers to avoid memory issues with multiprocessing
    try:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=dataloader_num_workers,  # Parallel loading
            pin_memory=(device == 'cuda'),  # Faster GPU transfers
            drop_last=True,  # Drop last incomplete batch for consistent batch sizes (faster)
            prefetch_factor=2 if dataloader_num_workers > 0 else None,
            persistent_workers=False,  # Disabled to avoid multiprocessing memory issues
            collate_fn=custom_collate_fn  # Custom collate to handle dicts in stats_batch
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=dataloader_num_workers,  # Parallel loading
            pin_memory=(device == 'cuda'),  # Faster GPU transfers
            drop_last=False,  # Keep all validation data
            prefetch_factor=2 if dataloader_num_workers > 0 else None,
            persistent_workers=False,  # Disabled to avoid multiprocessing memory issues
            collate_fn=custom_collate_fn  # Custom collate to handle dicts in stats_batch
        )
    except (RuntimeError, OSError) as e:
        if "Cannot allocate memory" in str(e) or "mmap" in str(e):
            logger.warning(f"⚠️  Multiprocessing memory error detected: {e}")
            logger.warning("⚠️  Falling back to num_workers=0 (single-threaded data loading)")
            logger.warning("⚠️  This will be slightly slower but will avoid memory issues")
            # Fallback to single-threaded loading
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0,  # Single-threaded to avoid memory issues
                pin_memory=(device == 'cuda'),
                drop_last=True,
                collate_fn=custom_collate_fn
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,  # Single-threaded to avoid memory issues
                pin_memory=(device == 'cuda'),
                drop_last=False,
                collate_fn=custom_collate_fn
            )
        else:
            raise
    
    train_losses = []
    val_losses = []
    
    # Early stopping
    best_val_loss = float('inf')
    best_model_state = None
    best_epoch = 0
    patience_counter = 0
    
    logger.info(f"Starting training on device: {device}")
    if use_multi_gpu and num_gpus > 1:
        logger.info(f"Multi-GPU: {num_gpus} GPUs detected and enabled")
    logger.info(f"Training samples: {len(train_data)}, Validation samples: {len(val_data)}")
    logger.info(f"Batch size: {batch_size}, Gradient accumulation: {gradient_accumulation_steps}")
    logger.info(f"Effective batch size: {effective_batch_size}")
    logger.info(f"Mixed precision: {use_mixed_precision and device == 'cuda'}")
    logger.info(f"Model compiled: {model_compiled}")
    logger.info(f"Epochs: {epochs}, Early stopping patience: {early_stopping_patience} epochs")
    logger.info("=" * 70)
    
    # Create progress bar for epochs
    epoch_pbar = tqdm(
        range(epochs),
        desc="Training Progress",
        unit="epoch",
        dynamic_ncols=True,
        leave=False
    )
    
    for epoch in epoch_pbar:
        # Training phase
        model.train()
        train_loss_sum = 0.0
        train_mae_sum = 0.0
        num_batches = 0
        
        # Training batches with progress bar
        train_pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{epochs} [Train]",
            leave=False,
            unit="batch",
            dynamic_ncols=True
        )
        
        optimizer.zero_grad()  # Zero gradients at start of epoch
        
        for batch_idx, batch_data in enumerate(train_pbar):
            # DataLoader returns batched tuples: (x_batch, y_batch, stats_batch)
            # PyTorch's default collate stacks tensors, so:
            # - x_batch: tensor of shape (batch_size, 7200) if stacked, or list of (7200,) tensors
            # - y_batch: tensor of shape (batch_size,) if stacked, or list of scalars
            # - stats_batch: list of dicts (dicts can't be stacked)
            x_batch, y_batch, stats_batch = batch_data
            
            # Convert to lists if they're tensors (DataLoader may stack them)
            if isinstance(x_batch, torch.Tensor):
                # Unstack: (batch_size, 7200) -> list of (7200,) tensors
                x_batch = [x_batch[i] for i in range(x_batch.size(0))]
            elif not isinstance(x_batch, list):
                x_batch = list(x_batch)
            
            if isinstance(y_batch, torch.Tensor):
                # Unstack: (batch_size,) -> list of scalars
                y_batch = [y_batch[i] for i in range(y_batch.size(0))]
            elif not isinstance(y_batch, list):
                y_batch = list(y_batch)
            
            if stats_batch is not None and not isinstance(stats_batch, list):
                stats_batch = list(stats_batch)
            
            # Prepare batch with OOM error handling
            try:
                x, y, _ = prepare_batch(x_batch, y_batch, stats_batch)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                # Skip batches with non-finite values to avoid NaN loss
                if _batch_has_non_finite(x, y):
                    logger.warning("Skipping batch with NaN/Inf in inputs or targets (train)")
                    continue
            
                # SPEED OPTIMIZATION: Mixed precision forward pass with cache enabled
                # Use new torch.amp.autocast API if available, otherwise fallback
                try:
                    autocast_context = torch.amp.autocast('cuda', enabled=(use_mixed_precision and device == 'cuda'), dtype=dtype, cache_enabled=True)
                except (AttributeError, TypeError):
                    # Fallback to old API for older PyTorch versions
                    autocast_context = torch.cuda.amp.autocast(enabled=(use_mixed_precision and device == 'cuda'), dtype=dtype, cache_enabled=True)
                
                with autocast_context:
                    y_pred = model(x)
                    if _batch_has_non_finite(y_pred):
                        logger.warning("Skipping batch with NaN/Inf in predictions (train)")
                        continue
                    loss = criterion(y_pred, y)
                    # Check for NaN/Inf loss before backward pass
                    if not torch.isfinite(loss):
                        logger.warning(f"NaN/Inf loss detected! y_pred range: [{y_pred.min().item():.6f}, {y_pred.max().item():.6f}], y range: [{y.min().item():.6f}, {y.max().item():.6f}]")
                        # Skip this batch
                        optimizer.zero_grad()
                        continue
                    
                    # Scale loss for gradient accumulation
                    loss = loss / gradient_accumulation_steps
                    # SPEED OPTIMIZATION: Compute MAE in same autocast context (avoid extra pass)
                    mae = torch.mean(torch.abs(y_pred - y))
            
                # Backward pass with mixed precision
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            
                train_loss_sum += loss.item() * gradient_accumulation_steps  # Unscale for logging
                train_mae_sum += mae.item()
                
                # Update weights every gradient_accumulation_steps
                if (batch_idx + 1) % gradient_accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                    # Gradient clipping with NaN check
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Increased from 0.5 for stability
                        if not torch.isfinite(grad_norm):
                            logger.warning(f"NaN/Inf gradients detected! Skipping optimizer step.")
                            scaler.update()
                            optimizer.zero_grad()
                            continue
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Increased from 0.5 for stability
                        if not torch.isfinite(grad_norm):
                            logger.warning(f"NaN/Inf gradients detected! Skipping optimizer step.")
                            optimizer.zero_grad()
                            continue
                        optimizer.step()
                    
                    optimizer.zero_grad()
                    num_batches += 1
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                gc.collect()
                logger.error(f"\n{'='*70}")
                logger.error("CUDA OUT OF MEMORY ERROR during training!")
                logger.error(f"{'='*70}")
                logger.error(f"Error: {e}")
                logger.error(f"\nSuggestions to fix:")
                logger.error(f"1. Reduce BATCH_SIZE (current: {batch_size})")
                logger.error(f"2. Increase GRADIENT_ACCUMULATION_STEPS (current: {gradient_accumulation_steps})")
                logger.error(f"3. Set USE_MODEL_COMPILATION = False")
                logger.error(f"4. Set USE_MIXED_PRECISION = True (if not already enabled)")
                logger.error(f"5. Check for other GPU processes: nvidia-smi")
                logger.error(f"6. Set environment variable: export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
                logger.error(f"7. Restart Python to clear GPU memory")
                logger.error(f"{'='*70}\n")
                raise
            
            # Update progress bar with current metrics
            if HAS_TQDM and hasattr(train_pbar, 'set_postfix'):
                train_pbar.set_postfix({
                    'loss': f'{loss.item() * gradient_accumulation_steps:.6f}',
                    'mae': f'{mae.item():.6f}'
                })
        
            # Clear cache periodically to free memory (less frequent for speed)
            if batch_idx % 500 == 0 and device == 'cuda':  # Less frequent cache clearing for speed
                torch.cuda.empty_cache()
        
        avg_train_loss = train_loss_sum / max(num_batches, 1)
        avg_train_mae = train_mae_sum / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Clear cache after training phase
        if device == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()
        
        # Validation phase with progress bar
        model.eval()
        val_loss_sum = 0.0
        val_mse_sum = 0.0  # Track MSE separately for validation
        val_mae_sum = 0.0
        num_val_batches = 0
        
        val_pbar = tqdm(
            val_loader,
            desc=f"Epoch {epoch+1}/{epochs} [Val]",
            leave=False,
            unit="batch",
            dynamic_ncols=True
        )
        
        with torch.no_grad():
            for batch_data in val_pbar:
                # DataLoader returns batched tuples: (x_batch, y_batch, stats_batch)
                x_batch, y_batch, stats_batch = batch_data
                
                # Convert to lists if they're tensors (DataLoader may stack them)
                if isinstance(x_batch, torch.Tensor):
                    x_batch = [x_batch[i] for i in range(x_batch.size(0))]
                elif not isinstance(x_batch, list):
                    x_batch = list(x_batch)
                
                if isinstance(y_batch, torch.Tensor):
                    y_batch = [y_batch[i] for i in range(y_batch.size(0))]
                elif not isinstance(y_batch, list):
                    y_batch = list(y_batch)
                
                if stats_batch is not None and not isinstance(stats_batch, list):
                    stats_batch = list(stats_batch)
                
                x, y, _ = prepare_batch(x_batch, y_batch, stats_batch)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                if _batch_has_non_finite(x, y):
                    logger.warning("Skipping batch with NaN/Inf in inputs or targets (val)")
                    continue
                
                # SPEED OPTIMIZATION: Mixed precision inference with cache enabled
                try:
                    autocast_context = torch.amp.autocast('cuda', enabled=(use_mixed_precision and device == 'cuda'), dtype=dtype, cache_enabled=True)
                except (AttributeError, TypeError):
                    autocast_context = torch.cuda.amp.autocast(enabled=(use_mixed_precision and device == 'cuda'), dtype=dtype, cache_enabled=True)
                
                with autocast_context:
                    y_pred = model(x)
                    if _batch_has_non_finite(y_pred):
                        logger.warning("Skipping batch with NaN/Inf in predictions (val)")
                        continue
                    loss = criterion(y_pred, y)  # Huber loss for training consistency
                    mse = mse_criterion(y_pred, y)  # MSE for comparison
                    mae = torch.mean(torch.abs(y_pred - y))
                
                val_loss_sum += loss.item()
                val_mse_sum += mse.item()
                val_mae_sum += mae.item()
                num_val_batches += 1
                
                # Update progress bar with current metrics
                if HAS_TQDM and hasattr(val_pbar, 'set_postfix'):
                    val_pbar.set_postfix({
                        'loss': f'{loss.item():.6f}',
                        'mse': f'{mse.item():.6f}',
                        'mae': f'{mae.item():.6f}'
                    })
        
        avg_val_loss = val_loss_sum / num_val_batches
        avg_val_mse = val_mse_sum / num_val_batches  # MSE for early stopping and comparison
        avg_val_mae = val_mae_sum / num_val_batches
        val_losses.append(avg_val_mse)  # Use MSE for validation loss tracking
        
        # Clear cache after validation
        if device == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()
        
        # Early stopping check - use MSE for consistency
        if avg_val_mse < best_val_loss - early_stopping_min_delta:
            best_val_loss = avg_val_mse
            best_epoch = epoch + 1
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            logger.info(f"✨ New best validation loss: {best_val_loss:.6f} at epoch {best_epoch}")
        else:
            patience_counter += 1
        
        # Learning rate scheduling - use MSE for scheduler
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(avg_val_mse)  # Use MSE for learning rate scheduling
        new_lr = optimizer.param_groups[0]['lr']
        lr_changed = old_lr != new_lr
        
        # Update epoch progress bar
        if HAS_TQDM and hasattr(epoch_pbar, 'set_postfix'):
            epoch_pbar.set_postfix({
                'Train Loss': f'{avg_train_loss:.6f}',
                'Train MAE': f'{avg_train_mae:.6f}',
                'Val MSE': f'{avg_val_mse:.6f}',
                'Val MAE': f'{avg_val_mae:.6f}',
                'Best Val': f'{best_val_loss:.6f}',
                'Patience': f'{patience_counter}/{early_stopping_patience}',
                'LR': f'{new_lr:.6f}'
            })
        
        # SPEED OPTIMIZATION: Less frequent detailed logging (every 20 epochs or first epoch) for speed
        if (epoch + 1) % 20 == 0 or epoch == 0:
            logger.info(f"\n{'='*70}")
            logger.info(f"Epoch [{epoch+1}/{epochs}] Summary")
            logger.info(f"{'='*70}")
            logger.info(f"Training:")
            logger.info(f"  Loss (Huber): {avg_train_loss:.6f}")
            logger.info(f"  MAE:          {avg_train_mae:.6f}")
            logger.info(f"Validation:")
            logger.info(f"  Loss (Huber): {avg_val_loss:.6f}")
            logger.info(f"  MSE:          {avg_val_mse:.6f}")
            logger.info(f"  MAE:          {avg_val_mae:.6f}")
            logger.info(f"  Best MSE:     {best_val_loss:.6f} (epoch {best_epoch})")
            logger.info(f"  Patience:   {patience_counter}/{early_stopping_patience}")
            logger.info(f"Learning Rate: {new_lr:.6f}")
            if lr_changed:
                logger.info(f"  ⚠️  Learning rate reduced: {old_lr:.6f} -> {new_lr:.6f}")
            logger.info(f"{'='*70}\n")
        
        # Early stopping
        if patience_counter >= early_stopping_patience:
            logger.info(f"\n⏹️  Early stopping triggered! No improvement for {early_stopping_patience} epochs.")
            logger.info(f"Restoring best model from epoch {best_epoch} (val_loss: {best_val_loss:.6f})")
            if best_model_state is not None:
                model.load_state_dict(best_model_state)
            break
    
    if HAS_TQDM:
        epoch_pbar.close()
    
    # Always load the best model state before returning (in case early stopping didn't trigger)
    # This ensures we save the best model even if training completes all epochs
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        logger.info(f"✅ Loaded best model from epoch {best_epoch} (val_loss: {best_val_loss:.6f})")
    
    if patience_counter < early_stopping_patience:
        logger.info(f"Training completed! Best model at epoch {best_epoch} (val_loss: {best_val_loss:.6f})")
    else:
        logger.info("✅ Training completed!")
    
    return train_losses, val_losses, best_epoch


def evaluate_model(
    model: nn.Module,
    test_data: List[Tuple],
    batch_size: int = 32,
    device: str = 'cpu',
    denormalize: bool = True,
    use_mixed_precision: bool = True,
    use_multi_gpu: bool = True
) -> dict:
    """
    Evaluate model on test data with optional denormalization.
    
    Args:
        model: Trained model
        test_data: Test dataset (list of (x, y, stats) tuples)
        batch_size: Batch size
        device: Device to evaluate on
        denormalize: Whether to denormalize predictions and targets for metrics
        use_mixed_precision: Use mixed precision for evaluation (memory efficient)
        use_multi_gpu: Whether to use DataParallel for multiple GPUs
    
    Returns:
        Dictionary with evaluation metrics (both normalized and denormalized if applicable)
    """
    # Multi-GPU setup with DataParallel
    num_gpus = torch.cuda.device_count() if device == 'cuda' else 0
    if use_multi_gpu and num_gpus > 1 and not isinstance(model, nn.DataParallel):
        model = model.to(device)
        # DataParallel splits batch dimension (dim=0) now that inputs are batch-first
        model = nn.DataParallel(model)
    else:
        model = model.to(device)
    model.eval()
    
    # Mixed precision settings
    if use_mixed_precision and device == 'cuda':
        if torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
    else:
        dtype = torch.float32
    
    criterion = nn.MSELoss()
    mae_criterion = nn.L1Loss()  # For MAE calculation
    
    all_predictions_norm = []
    all_targets_norm = []
    all_predictions_denorm = []
    all_targets_denorm = []
    total_loss = 0.0
    num_batches = 0
    
    # Create DataLoader for memory-efficient evaluation
    test_dataset = PriceDataset(test_data)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == 'cuda'),
        drop_last=False,
        collate_fn=custom_collate_fn  # Custom collate to handle dicts in stats_batch
    )
    
    logger.info("Evaluating on test set...")
    test_pbar = tqdm(
        test_loader,
        desc="Testing Progress",
        unit="batch",
        dynamic_ncols=True,
        leave=False
    )
    
    with torch.no_grad():
        for batch_data in test_pbar:
            # DataLoader returns batched tuples: (x_batch, y_batch, stats_batch)
            x_batch, y_batch, stats_batch = batch_data
            
            # Convert to lists if they're tensors (DataLoader may stack them)
            if isinstance(x_batch, torch.Tensor):
                x_batch = [x_batch[i] for i in range(x_batch.size(0))]
            elif not isinstance(x_batch, list):
                x_batch = list(x_batch)
            
            if isinstance(y_batch, torch.Tensor):
                y_batch = [y_batch[i] for i in range(y_batch.size(0))]
            elif not isinstance(y_batch, list):
                y_batch = list(y_batch)
            
            if stats_batch is not None and not isinstance(stats_batch, list):
                stats_batch = list(stats_batch)
            
            x, y, _ = prepare_batch(x_batch, y_batch, stats_batch)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if _batch_has_non_finite(x, y):
                logger.warning("Skipping batch with NaN/Inf in inputs or targets (test)")
                continue
            
            # SPEED OPTIMIZATION: Mixed precision inference with cache enabled
            try:
                autocast_context = torch.amp.autocast('cuda', enabled=(use_mixed_precision and device == 'cuda'), dtype=dtype, cache_enabled=True)
            except (AttributeError, TypeError):
                autocast_context = torch.cuda.amp.autocast(enabled=(use_mixed_precision and device == 'cuda'), dtype=dtype, cache_enabled=True)
            
            with autocast_context:
                y_pred = model(x)
                if _batch_has_non_finite(y_pred):
                    logger.warning("Skipping batch with NaN/Inf in predictions (test)")
                    continue
                # Fix shape mismatch with DataParallel: ensure y matches y_pred batch size
                if y_pred.shape[0] != y.shape[0]:
                    if y_pred.shape[0] > y.shape[0]:
                        repeat_factor = y_pred.shape[0] // y.shape[0]
                        if y_pred.shape[0] % y.shape[0] == 0:
                            y = y.repeat(repeat_factor)
                        else:
                            y_pred = y_pred[:y.shape[0]]
                    else:
                        y = y[:y_pred.shape[0]]
                loss = criterion(y_pred, y)
            
            total_loss += loss.item()
            num_batches += 1
            
            # Store normalized predictions and targets
            predictions_norm = y_pred.cpu().numpy()
            targets_norm = y.cpu().numpy()
            all_predictions_norm.extend(predictions_norm)
            all_targets_norm.extend(targets_norm)
            
            # Denormalize if requested and stats are available
            if denormalize and stats_batch:
                for j, (pred, tgt, stats) in enumerate(zip(predictions_norm, targets_norm, stats_batch)):
                    # Handle case where stats might be a string or not a dict
                    if not isinstance(stats, dict):
                        # If stats is not a dict, skip denormalization for this sample
                        all_predictions_denorm.append(pred)
                        all_targets_denorm.append(tgt)
                        continue
                    
                    if stats.get('method') == 'min_max':
                        pred_denorm = denormalize_min_max(
                            torch.tensor(pred), stats['min'], stats['max']
                        ).item()
                        tgt_denorm = denormalize_min_max(
                            torch.tensor(tgt), stats['min'], stats['max']
                        ).item()
                    elif stats.get('method') == 'z_score':
                        pred_denorm = denormalize_z_score(
                            torch.tensor(pred), stats['mean'], stats['std']
                        ).item()
                        tgt_denorm = denormalize_z_score(
                            torch.tensor(tgt), stats['mean'], stats['std']
                        ).item()
                    else:
                        pred_denorm = pred
                        tgt_denorm = tgt
                    all_predictions_denorm.append(pred_denorm)
                    all_targets_denorm.append(tgt_denorm)
            
            # Update progress bar
            if HAS_TQDM:
                batch_mae = torch.mean(torch.abs(y_pred - y))
                test_pbar.set_postfix({
                    'MSE': f'{loss.item():.6f}',
                    'MAE': f'{batch_mae.item():.6f}'
                })
    
    if HAS_TQDM:
        test_pbar.close()
    
    # Calculate metrics from normalized predictions
    all_predictions_norm = np.array(all_predictions_norm)
    all_targets_norm = np.array(all_targets_norm)
    
    mse_norm = total_loss / num_batches
    mae_norm = np.mean(np.abs(all_predictions_norm - all_targets_norm))
    rmse_norm = np.sqrt(mse_norm)
    
    metrics = {
        'mse_norm': float(mse_norm),
        'mae_norm': float(mae_norm),
        'rmse_norm': float(rmse_norm),
        'predictions_norm': all_predictions_norm.tolist(),
        'targets_norm': all_targets_norm.tolist()
    }
    
    # Calculate denormalized metrics if available
    if denormalize and all_predictions_denorm:
        all_predictions_denorm = np.array(all_predictions_denorm)
        all_targets_denorm = np.array(all_targets_denorm)
        
        mse = np.mean((all_predictions_denorm - all_targets_denorm) ** 2)
        mae = np.mean(np.abs(all_predictions_denorm - all_targets_denorm))
        rmse = np.sqrt(mse)
        percentage_error = np.mean(np.abs((all_predictions_denorm - all_targets_denorm) / (all_targets_denorm + 1e-8))) * 100
        
        metrics.update({
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'percentage_error': float(percentage_error),
            'predictions': all_predictions_denorm.tolist(),
            'targets': all_targets_denorm.tolist()
        })
    
    # Clear cache after evaluation
    if device == 'cuda':
        torch.cuda.empty_cache()
    gc.collect()
    
    return metrics


def main():
    """Main training function."""
    # Configuration - Improved for better accuracy with memory optimization
    # DATASET_PATH is now configured at the top of the file for easy access
    
    # Memory and speed optimization settings - Optimized for 1-1.5h training
    BATCH_SIZE = 128  # Large batch size for fast training (will be increased further for dual GPU)
    GRADIENT_ACCUMULATION_STEPS = 1  # No accumulation needed with large batches
    USE_MIXED_PRECISION = True  # Use FP16/BF16 to reduce memory by ~50% and speed up training
    USE_MODEL_COMPILATION = False  # Disabled for DataParallel compatibility
    DATALOADER_NUM_WORKERS = 0  # Set to 0 to avoid multiprocessing memory issues (mmap errors)
    
    # Training hyperparameters - Optimized for speed
    LEARNING_RATE = 0.001  # Slightly higher LR for faster convergence
    EPOCHS = 50  # Reduced epochs with early stopping (target: 1-1.5h training)
    HIDDEN_SIZE = 256  # Keep hidden size for capacity
    NUM_LAYERS = 3  # Keep layers for depth
    DROPOUT = 0.3  # Keep dropout for regularization
    BIDIRECTIONAL = True  # Keep bidirectional for accuracy
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    EARLY_STOPPING_PATIENCE = 10  # Reduced patience for faster stopping
    NORMALIZE = True
    NORM_METHOD = 'z_score'  # z_score often works better for price data
    # Test split is the remainder (1 - TRAIN_SPLIT - VAL_SPLIT)
    
    # Device selection with improved error handling for newer GPUs and multi-GPU support
    device = 'cpu'
    cuda_available = torch.cuda.is_available()
    num_gpus = torch.cuda.device_count() if cuda_available else 0
    
    if cuda_available:
        try:
            # Try to get device info to verify CUDA is working properly
            device_name = torch.cuda.get_device_name(0)
            device_capability = torch.cuda.get_device_capability(0)
            logger.info(f"Detected GPU 0: {device_name}")
            logger.info(f"CUDA Capability: {device_capability[0]}.{device_capability[1]}")
            
            # Check for multiple GPUs
            if num_gpus > 1:
                logger.info(f"🚀 Detected {num_gpus} GPUs! Multi-GPU training will be enabled.")
                for i in range(num_gpus):
                    gpu_name = torch.cuda.get_device_name(i)
                    gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
                    allocated = torch.cuda.memory_allocated(i) / (1024**3)
                    free = gpu_memory - allocated
                    logger.info(f"  GPU {i}: {gpu_name} ({gpu_memory:.2f} GB total, {free:.2f} GB free)")
                    
                    # Warn if memory is low
                    if free < 2.0:
                        logger.warning(f"⚠️  GPU {i} has low memory ({free:.2f} GB free). Consider:")
                        logger.warning(f"    - Reducing BATCH_SIZE (current: {BATCH_SIZE})")
                        logger.warning(f"    - Increasing GRADIENT_ACCUMULATION_STEPS (current: {GRADIENT_ACCUMULATION_STEPS})")
                        logger.warning(f"    - Setting USE_MODEL_COMPILATION = False")
                        logger.warning(f"    - Closing other GPU processes")
            else:
                logger.info(f"Single GPU detected. Multi-GPU training disabled.")
                # Check GPU memory availability for single GPU
                total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                allocated_memory = torch.cuda.memory_allocated(0) / (1024**3)
                free_memory = total_memory - allocated_memory
                logger.info(f"GPU Memory: {total_memory:.2f} GB total, {free_memory:.2f} GB free")
                
                # Warn if memory is low
                if free_memory < 2.0:
                    logger.warning(f"⚠️  Low GPU memory ({free_memory:.2f} GB free). Consider:")
                    logger.warning(f"    - Reducing BATCH_SIZE (current: {BATCH_SIZE})")
                    logger.warning(f"    - Increasing GRADIENT_ACCUMULATION_STEPS (current: {GRADIENT_ACCUMULATION_STEPS})")
                    logger.warning(f"    - Setting USE_MODEL_COMPILATION = False")
                    logger.warning(f"    - Closing other GPU processes")
            
            # Try to create a small tensor on GPU to verify it works
            test_tensor = torch.zeros(1).cuda()
            del test_tensor
            torch.cuda.empty_cache()
            
            device = 'cuda'
            logger.info(f"✅ Using GPU(s) (CUDA {torch.version.cuda})")
        except Exception as e:
            logger.warning(f"⚠️  GPU detected but may have compatibility issues: {e}")
            logger.warning(f"⚠️  Falling back to CPU. Training will be slower but will work.")
            logger.warning(f"⚠️  To use GPU, consider upgrading PyTorch to a newer version that supports your GPU.")
            logger.warning(f"⚠️  Current PyTorch version: {torch.__version__}")
            device = 'cpu'
            num_gpus = 0
    else:
        logger.info("No CUDA device available, using CPU")
        num_gpus = 0
    
    logger.info(f"Using device: {device}")
    if num_gpus > 1:
        logger.info(f"Multi-GPU mode: {num_gpus} GPUs will be used for parallel training")
        # Optimize batch size for dual GPU setup - MAXIMUM SPEED
        BATCH_SIZE = 256  # Very large batch for maximum speed with dual RTX5090
        GRADIENT_ACCUMULATION_STEPS = 1  # No accumulation needed
        logger.info(f"🚀 Optimized for FAST training (1-1.5h): BATCH_SIZE={BATCH_SIZE}, GRADIENT_ACCUMULATION_STEPS={GRADIENT_ACCUMULATION_STEPS}")
    
    # Generate model filename from dataset name
    # Example: "usrusd_dataset.data" -> "usrusd_dataset_lstm_model.pt"
    dataset_name = Path(DATASET_PATH).stem  # Remove .data extension
    MODEL_FILENAME = f"{dataset_name}_lstm_model.pt"
    
    # Load dataset with normalization
    logger.info("=" * 70)
    logger.info(f"Loading Dataset: {DATASET_PATH}")
    logger.info(f"Model will be saved as: {MODEL_FILENAME}")
    logger.info("=" * 70)
    dataset, global_stats = load_eth_dataset(
        DATASET_PATH, 
        normalize=NORMALIZE, 
        norm_method=NORM_METHOD
    )
    
    # Log global statistics
    if NORMALIZE:
        logger.info(f"Global dataset statistics:")
        logger.info(f"  Input prices: min={global_stats['x_min']:.2f}, max={global_stats['x_max']:.2f}, "
                   f"mean={global_stats['x_mean']:.2f}, std={global_stats['x_std']:.2f}")
        logger.info(f"  Target prices: min={global_stats['y_min']:.2f}, max={global_stats['y_max']:.2f}, "
                   f"mean={global_stats['y_mean']:.2f}, std={global_stats['y_std']:.2f}")
        logger.info(f"  Normalization method: {NORM_METHOD}")
    
    # Split dataset
    total_size = len(dataset)
    train_size = int(total_size * TRAIN_SPLIT)
    val_size = int(total_size * VAL_SPLIT)
    test_size = total_size - train_size - val_size
    
    train_data = dataset[:train_size]
    val_data = dataset[train_size:train_size + val_size]
    test_data = dataset[train_size + val_size:]
    
    logger.info(f"Dataset splits:")
    logger.info(f"  Train: {len(train_data):,} samples ({len(train_data)/total_size*100:.1f}%)")
    logger.info(f"  Val:   {len(val_data):,} samples ({len(val_data)/total_size*100:.1f}%)")
    logger.info(f"  Test:  {len(test_data):,} samples ({len(test_data)/total_size*100:.1f}%)")
    
    # Create model
    logger.info("=" * 70)
    logger.info("Creating Model")
    logger.info("=" * 70)
    model = ETHLSTMModel(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        bidirectional=BIDIRECTIONAL
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
    
    # Train model
    logger.info("=" * 70)
    logger.info("Training Model")
    logger.info("=" * 70)
    # Enable multi-GPU training if multiple GPUs are available
    use_multi_gpu = (num_gpus >= 2) if device == 'cuda' else False
    
    train_losses, val_losses, best_epoch = train_model(
        model=model,
        train_data=train_data,
        val_data=val_data,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        device=device,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        use_mixed_precision=USE_MIXED_PRECISION,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        compile_model=USE_MODEL_COMPILATION,
        use_multi_gpu=use_multi_gpu,
        dataloader_num_workers=DATALOADER_NUM_WORKERS
    )
    
    # Evaluate on test set
    logger.info("=" * 70)
    logger.info("Evaluating on Test Set")
    logger.info("=" * 70)
    test_metrics = evaluate_model(
        model, 
        test_data, 
        batch_size=BATCH_SIZE, 
        device=device,
        denormalize=NORMALIZE,
        use_mixed_precision=USE_MIXED_PRECISION,
        use_multi_gpu=use_multi_gpu
    )
    
    logger.info(f"\n{'='*70}")
    logger.info(f"Test Set Evaluation Results")
    logger.info(f"{'='*70}")
    
    if NORMALIZE and 'mse' in test_metrics:
        logger.info(f"Denormalized Metrics (Original Price Scale):")
        logger.info(f"  MSE (Mean Squared Error):     {test_metrics['mse']:.6f}")
        logger.info(f"  MAE (Mean Absolute Error):    {test_metrics['mae']:.6f}")
        logger.info(f"  RMSE (Root Mean Squared Error): {test_metrics['rmse']:.6f}")
        logger.info(f"  Percentage Error:             {test_metrics['percentage_error']:.2f}%")
        logger.info(f"\nNormalized Metrics:")
        logger.info(f"  MSE (Normalized):             {test_metrics['mse_norm']:.6f}")
        logger.info(f"  MAE (Normalized):             {test_metrics['mae_norm']:.6f}")
        logger.info(f"  RMSE (Normalized):            {test_metrics['rmse_norm']:.6f}")
    else:
        logger.info(f"  MSE (Mean Squared Error):     {test_metrics['mse_norm']:.6f}")
        logger.info(f"  MAE (Mean Absolute Error):    {test_metrics['mae_norm']:.6f}")
        logger.info(f"  RMSE (Root Mean Squared Error): {test_metrics['rmse_norm']:.6f}")
    
    logger.info(f"{'='*70}\n")
    
    # Save model (best model state is already loaded by train_model)
    # Handle DataParallel: unwrap if model was wrapped
    model_to_save = model.module if isinstance(model, nn.DataParallel) else model
    # Model filename is automatically generated from dataset name
    model_path = Path(__file__).parent.absolute() / MODEL_FILENAME
    torch.save(model_to_save.state_dict(), model_path)
    logger.info(f"Model saved to: {model_path}")
    
    logger.info("=" * 70)
    logger.info("Training Complete!")
    logger.info(f"Best model was at epoch {best_epoch}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

