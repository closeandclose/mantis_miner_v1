"""
Utility functions to convert bullish_score to embedding vectors.

bullish_score ranges from -1 (bearish) to 1 (bullish), with 0 being neutral.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from typing import List, Dict, Optional, Callable
import config

# Optional import for prediction monitoring
try:
    from prediction_monitor import get_monitor
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False
    get_monitor = None


def calculate_confidence_from_bullish_score(
    bullish_score: float,
    method: str = "adaptive"
) -> float:
    """
    Calculate confidence value from bullish_score using various methods.
    
    Args:
        bullish_score: Value from -1 (bearish) to 1 (bullish)
        method: Method to calculate confidence:
            - "adaptive": Enhanced confidence with signal strength weighting (RECOMMENDED)
            - "absolute": confidence = |bullish_score| (simple)
            - "squared": confidence = bullish_score^2 (more conservative)
            - "sigmoid": confidence = 1 / (1 + exp(-k * |bullish_score|)) (smooth)
            - "linear_clip": confidence = min(1.0, |bullish_score| * scale) (scaled)
    
    Returns:
        Confidence value in [0, 1] range
    
    Example:
        >>> calculate_confidence_from_bullish_score(0.75)
        0.82  # Adaptive method enhances strong signals
        >>> calculate_confidence_from_bullish_score(0.5, method="squared")
        0.25
        >>> calculate_confidence_from_bullish_score(0.8, method="sigmoid")
        0.88
    """
    bullish_score = np.clip(bullish_score, -1.0, 1.0)
    abs_score = abs(bullish_score)
    
    if method == "adaptive":
        # Enhanced adaptive confidence: rewards strong signals more
        # Uses a combination of absolute value and sigmoid for smooth transitions
        # Strong signals (>0.7) get boosted confidence, weak signals (<0.3) get reduced
        if abs_score > 0.7:
            # Strong signal: boost confidence using sigmoid
            k = 4.0
            sigmoid_conf = 1.0 / (1.0 + np.exp(-k * abs_score))
            # Combine with absolute for better calibration
            confidence = 0.7 * sigmoid_conf + 0.3 * abs_score
            # Additional boost for very strong signals
            if abs_score > 0.85:
                confidence = min(1.0, confidence * 1.1)
        elif abs_score > 0.3:
            # Medium signal: use sigmoid for smooth transition
            k = 3.0
            confidence = 1.0 / (1.0 + np.exp(-k * abs_score))
        else:
            # Weak signal: reduce confidence to avoid overconfidence
            confidence = abs_score * 0.7  # Scale down weak signals
        return float(np.clip(confidence, 0.0, 1.0))
    
    elif method == "absolute":
        # Simple: confidence equals absolute value of bullish_score
        return float(abs_score)
    
    elif method == "squared":
        # More conservative: confidence = score^2
        # Weak signals (0.5) → 0.25 confidence, strong signals (1.0) → 1.0 confidence
        return float(abs_score ** 2)
    
    elif method == "sigmoid":
        # Smooth sigmoid function: more gradual transition
        # k controls steepness (higher k = steeper)
        k = 3.0
        return float(1.0 / (1.0 + np.exp(-k * abs_score)))
    
    elif method == "linear_clip":
        # Scaled linear: confidence = min(1.0, |score| * scale)
        # Useful if you want to scale confidence differently
        scale = 1.2  # Scale factor (can be adjusted)
        return float(np.clip(abs_score * scale, 0.0, 1.0))
    
    else:
        # Default to adaptive
        return calculate_confidence_from_bullish_score(bullish_score, method="adaptive")


def calculate_confidence_from_uncertainty(
    uncertainty: float,
    max_uncertainty: float = 1.0
) -> float:
    """
    Calculate confidence from uncertainty/volatility measure.
    
    Args:
        uncertainty: Uncertainty measure (higher = more uncertain)
        max_uncertainty: Maximum expected uncertainty (for normalization)
    
    Returns:
        Confidence value in [0, 1] range (higher uncertainty → lower confidence)
    
    Example:
        >>> calculate_confidence_from_uncertainty(0.3, max_uncertainty=1.0)
        0.7  # 1.0 - 0.3/1.0
    """
    uncertainty = max(0.0, float(uncertainty))
    max_uncertainty = max(1e-6, float(max_uncertainty))
    confidence = 1.0 - min(1.0, uncertainty / max_uncertainty)
    return float(np.clip(confidence, 0.0, 1.0))


def calculate_confidence_from_accuracy(
    historical_accuracy: float,
    min_accuracy: float = 0.5,
    max_accuracy: float = 1.0
) -> float:
    """
    Calculate confidence from historical prediction accuracy.
    
    Args:
        historical_accuracy: Historical accuracy rate (0 to 1)
        min_accuracy: Minimum accuracy to map to confidence 0
        max_accuracy: Maximum accuracy to map to confidence 1
    
    Returns:
        Confidence value in [0, 1] range
    
    Example:
        >>> calculate_confidence_from_accuracy(0.75, min_accuracy=0.5, max_accuracy=1.0)
        0.5  # (0.75 - 0.5) / (1.0 - 0.5)
    """
    accuracy = np.clip(historical_accuracy, 0.0, 1.0)
    if max_accuracy <= min_accuracy:
        return 0.5  # Default if invalid range
    
    # Linear mapping from [min_accuracy, max_accuracy] to [0, 1]
    confidence = (accuracy - min_accuracy) / (max_accuracy - min_accuracy)
    return float(np.clip(confidence, 0.0, 1.0))


def calculate_confidence_from_signal_strength(
    bullish_score: float,
    signal_strength: float,
    normalize: bool = True
) -> float:
    """
    Calculate confidence from bullish_score and additional signal strength indicator.
    
    Args:
        bullish_score: Value from -1 (bearish) to 1 (bullish)
        signal_strength: Additional signal strength measure (0 to 1 or raw value)
        normalize: If True, assumes signal_strength is in [0, 1]. If False, normalizes it.
    
    Returns:
        Confidence value in [0, 1] range
    
    Example:
        >>> calculate_confidence_from_signal_strength(0.75, 0.8)
        0.8  # Uses signal_strength directly
    """
    bullish_score = np.clip(bullish_score, -1.0, 1.0)
    
    if normalize:
        signal_strength = np.clip(signal_strength, 0.0, 1.0)
    else:
        # Normalize signal_strength to [0, 1] if needed
        signal_strength = np.clip(signal_strength, 0.0, float('inf'))
        if signal_strength > 0:
            # Assume max reasonable signal strength is 1.0
            signal_strength = min(1.0, signal_strength)
        else:
            signal_strength = 0.0
    
    # Combine bullish_score magnitude with signal strength
    # You can use different combinations:
    # Option 1: Use signal_strength directly
    confidence = signal_strength
    
    # Option 2: Weighted combination (uncomment to use)
    # confidence = 0.7 * signal_strength + 0.3 * abs(bullish_score)
    
    return float(np.clip(confidence, 0.0, 1.0))


def bullish_score_to_binary_embedding(bullish_score: float, confidence: Optional[float] = None) -> List[float]:
    """
    Convert bullish_score to a 2-dimensional binary embedding with improved confidence.
    
    Validators require all values to be in [-1.0, 1.0] range.
    
    Args:
        bullish_score: Value from -1 (bearish) to 1 (bullish)
        confidence: Optional confidence value (0 to 1). If None, uses adaptive method
    
    Returns:
        2-dimensional embedding vector [value1, value2] in [-1.0, 1.0] range
        - value1: Direction (bullish_score) in [-1, 1]
        - value2: Confidence mapped from [0, 1] to [-1, 1] using: 2*confidence - 1
    
    Example:
        >>> bullish_score_to_binary_embedding(0.75)
        [0.75, 0.64]  # [direction, confidence_mapped] - adaptive confidence
        >>> bullish_score_to_binary_embedding(-0.5, confidence=0.8)
        [-0.5, 0.6]  # [direction, confidence_mapped: 2*0.8-1=0.6]
    """
    bullish_score = np.clip(bullish_score, -1.0, 1.0)
    
    if confidence is None:
        # Use adaptive confidence calculation for better calibration
        confidence = calculate_confidence_from_bullish_score(bullish_score, method="adaptive")
    else:
        confidence = np.clip(confidence, 0.0, 1.0)
    
    # Binary embedding: [direction, confidence]
    # value1: bullish_score represents the directional prediction
    # value2: confidence mapped from [0, 1] to [-1, 1] for validator compatibility
    # Mapping: confidence [0, 1] -> [-1, 1] using linear transformation
    # confidence=0 -> -1, confidence=0.5 -> 0, confidence=1 -> 1
    value1 = float(bullish_score)
    value2 = float(2.0 * confidence - 1.0)  # Map [0, 1] to [-1, 1]
    
    # Ensure both values are in [-1, 1] range (validator requirement)
    return [float(np.clip(value1, -1.0, 1.0)), float(np.clip(value2, -1.0, 1.0))]


def bullish_score_to_lbfgs_embedding(
    bullish_score: float, 
    confidence: Optional[float] = None,
    q_base: float = 0.5
) -> List[float]:
    """
    Convert bullish_score to a 17-dimensional LBFGS embedding.
    
    Args:
        bullish_score: Value from -1 (bearish) to 1 (bullish)
        confidence: Optional confidence value (0 to 1). If None, uses |bullish_score|
        q_base: Base probability for Q values (default 0.5)
    
    Returns:
        17-dimensional embedding vector:
        - [0:5]: p[0..4] probability distribution over 5 buckets
        - [5:8]: Q(c=0) probabilities for [0.5σ, 1.0σ, 2.0σ]
        - [8:11]: Q(c=1) probabilities for [0.5σ, 1.0σ, 2.0σ]
        - [11:14]: Q(c=3) probabilities for [0.5σ, 1.0σ, 2.0σ]
        - [14:17]: Q(c=4) probabilities for [0.5σ, 1.0σ, 2.0σ]
    
    Example:
        >>> embedding = bullish_score_to_lbfgs_embedding(0.8, confidence=0.7)
        >>> len(embedding)
        17
        >>> sum(embedding[0:5])  # p values should sum to 1.0
        1.0
    """
    bullish_score = np.clip(bullish_score, -1.0, 1.0)
    
    if confidence is None:
        # Use adaptive confidence for better LBFGS calibration
        confidence = calculate_confidence_from_bullish_score(bullish_score, method="adaptive")
    else:
        confidence = np.clip(confidence, 0.0, 1.0)
    
    # Convert bullish_score to probability distribution over 5 buckets
    # p[0]: z ≤ -2σ (very bearish)
    # p[1]: -2σ < z < -1σ (bearish)
    # p[2]: -1σ ≤ z ≤ 1σ (neutral)
    # p[3]: 1σ < z < 2σ (bullish)
    # p[4]: z ≥ 2σ (very bullish)
    
    # Map bullish_score to bucket probabilities
    # Use a softmax-like distribution centered around the bullish_score
    # Convert bullish_score from [-1, 1] to bucket indices [0, 4]
    center_bucket = 2.0 + bullish_score * 2.0  # Maps -1->0, 0->2, 1->4
    
    # Create a probability distribution using a Gaussian-like shape
    buckets = np.array([0, 1, 2, 3, 4], dtype=float)
    # Use confidence to control the spread
    spread = max(0.5, 2.0 - confidence * 1.5)
    weights = np.exp(-0.5 * ((buckets - center_bucket) / spread) ** 2)
    
    # Normalize to ensure sum = 1.0
    p = weights / weights.sum()
    
    # Ensure all probabilities are in (0, 1) and sum to 1.0
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    p = p / p.sum()
    
    # Q values: probabilities for opposite moves
    # For negative buckets (c=0, c=1): opposite is UP
    # For positive buckets (c=3, c=4): opposite is DOWN
    
    # Q values depend on the bullish_score and confidence
    # If bullish (positive score), negative buckets have higher Q (more likely to reverse up)
    # If bearish (negative score), positive buckets have higher Q (more likely to reverse down)
    
    # Base Q values - probabilities of opposite moves
    q_base = np.clip(q_base, 1e-6, 1.0 - 1e-6)
    
    # Adjust Q based on bullish_score and confidence
    # For c=0,1 (negative buckets): opposite is UP
    #   - If bullish (positive score), more likely to reverse up → higher Q
    #   - If bearish (negative score), less likely to reverse up → lower Q
    # For c=3,4 (positive buckets): opposite is DOWN
    #   - If bearish (negative score), more likely to reverse down → higher Q
    #   - If bullish (positive score), less likely to reverse down → lower Q
    
    # Enhanced Q-value calibration: use confidence and signal strength
    # Higher confidence + stronger signal = more pronounced Q adjustments
    # This improves LBFGS salience scoring (weighted 3.5x for ETH, 2.875x for BTC)
    signal_strength = abs(bullish_score)
    combined_confidence = (confidence + signal_strength) / 2.0  # Average of both
    
    # Scale adjustment more dynamically based on combined confidence
    # Strong signals with high confidence get larger adjustments
    adjustment_scale = combined_confidence * 0.25  # Increased from 0.15 for better calibration
    
    if bullish_score > 0:
        # Bullish: negative buckets more likely to reverse up
        q_c0 = q_base + bullish_score * adjustment_scale  # UP reversal for c=0
        q_c1 = q_base + bullish_score * adjustment_scale * 0.8  # UP reversal for c=1
        q_c3 = q_base - bullish_score * adjustment_scale * 0.6  # DOWN reversal for c=3 (less likely)
        q_c4 = q_base - bullish_score * adjustment_scale * 0.8  # DOWN reversal for c=4 (less likely)
    elif bullish_score < 0:
        # Bearish: positive buckets more likely to reverse down
        q_c0 = q_base + bullish_score * adjustment_scale * 0.6  # UP reversal for c=0 (less likely)
        q_c1 = q_base + bullish_score * adjustment_scale * 0.8  # UP reversal for c=1 (less likely)
        q_c3 = q_base - bullish_score * adjustment_scale * 0.8  # DOWN reversal for c=3
        q_c4 = q_base - bullish_score * adjustment_scale  # DOWN reversal for c=4
    else:
        # Neutral: use base Q values for all
        q_c0 = q_base
        q_c1 = q_base
        q_c3 = q_base
        q_c4 = q_base
    
    # Create Q values for each threshold [0.5σ, 1.0σ, 2.0σ]
    # Higher thresholds are less likely to be hit
    q_c0_vals = [
        np.clip(q_c0, 1e-6, 1.0 - 1e-6),
        np.clip(q_c0 * 0.6, 1e-6, 1.0 - 1e-6),
        np.clip(q_c0 * 0.3, 1e-6, 1.0 - 1e-6)
    ]
    q_c1_vals = [
        np.clip(q_c1, 1e-6, 1.0 - 1e-6),
        np.clip(q_c1 * 0.6, 1e-6, 1.0 - 1e-6),
        np.clip(q_c1 * 0.3, 1e-6, 1.0 - 1e-6)
    ]
    q_c3_vals = [
        np.clip(q_c3, 1e-6, 1.0 - 1e-6),
        np.clip(q_c3 * 0.6, 1e-6, 1.0 - 1e-6),
        np.clip(q_c3 * 0.3, 1e-6, 1.0 - 1e-6)
    ]
    q_c4_vals = [
        np.clip(q_c4, 1e-6, 1.0 - 1e-6),
        np.clip(q_c4 * 0.6, 1e-6, 1.0 - 1e-6),
        np.clip(q_c4 * 0.3, 1e-6, 1.0 - 1e-6)
    ]
    
    # Combine into 17-dimensional vector
    embedding = (
        p.tolist() +
        q_c0_vals +
        q_c1_vals +
        q_c3_vals +
        q_c4_vals
    )
    
    return [float(v) for v in embedding]


def generate_embeddings_from_bullish_scores(
    bullish_scores: Dict[str, float],
    confidences: Optional[Dict[str, float]] = None
) -> Dict[str, List[float]]:
    """
    Generate embeddings for all challenges from a dictionary of bullish_scores.
    
    Args:
        bullish_scores: Dictionary mapping ticker to bullish_score (-1 to 1)
        confidences: Optional dictionary mapping ticker to confidence (0 to 1)
    
    Returns:
        Dictionary mapping ticker to embedding vector
    
    Example:
        >>> scores = {"ETH": 0.75, "EURUSD": -0.3, "ETHLBFGS": 0.8}
        >>> embeddings = generate_embeddings_from_bullish_scores(scores)
        >>> embeddings["ETH"]  # 2-dim binary embedding
        [0.75, -0.25]
        >>> embeddings["ETHLBFGS"]  # 17-dim LBFGS embedding
        [0.02, 0.14, 0.68, 0.14, 0.02, ...]
    """
    embeddings = {}
    confidences = confidences or {}
    
    for challenge in config.CHALLENGES:
        ticker = challenge["ticker"]
        dim = challenge["dim"]
        loss_func = challenge.get("loss_func", "binary")
        
        bullish_score = bullish_scores.get(ticker, 0.0)
        confidence = confidences.get(ticker, None)
        
        if dim == 2 and loss_func == "binary":
            embeddings[ticker] = bullish_score_to_binary_embedding(bullish_score, confidence)
        elif dim == 17 and loss_func == "lbfgs":
            embeddings[ticker] = bullish_score_to_lbfgs_embedding(bullish_score, confidence)
        else:
            # Fallback: create zero vector of appropriate dimension
            embeddings[ticker] = [0.0] * dim
        
        # Sanitize embedding to ensure validator compliance
        embeddings[ticker] = sanitize_embedding_for_validator(
            embeddings[ticker], dim, loss_func
        )
    
    return embeddings


def sanitize_embedding_for_validator(
    embedding: List[float],
    dim: int,
    loss_func: str = "binary"
) -> List[float]:
    """
    Sanitize embedding to ensure it meets validator requirements.
    
    Validator requirements:
    - Binary embeddings: All values in [-1.0, 1.0]
    - LBFGS embeddings: p[0:5] in (1e-6, 1-1e-6), sum=1.0; Q[5:17] in (1e-6, 1-1e-6)
    - HITFIRST embeddings: All values in [-1.0, 1.0]
    - All values must be float type
    
    Args:
        embedding: The embedding vector to sanitize
        dim: Expected dimension
        loss_func: Type of challenge ("binary", "lbfgs", or "hitfirst")
    
    Returns:
        Sanitized embedding vector that meets validator requirements
    """
    if len(embedding) != dim:
        # Return zero vector if dimension mismatch
        return [0.0] * dim
    
    if loss_func == "binary":
        # Binary: all values must be in [-1.0, 1.0]
        return [float(np.clip(float(v), -1.0, 1.0)) for v in embedding]
    
    elif loss_func == "lbfgs":
        if dim != 17:
            return [0.0] * dim
        
        # LBFGS: p[0:5] probabilities, Q[5:17] probabilities
        arr = np.asarray(embedding, dtype=float)
        if arr.shape != (17,):
            return [0.0] * 17
        
        # Sanitize p[0:5]: clamp to (1e-6, 1-1e-6) then renormalize
        p = np.clip(arr[0:5], 1e-6, 1.0 - 1e-6)
        s = float(np.sum(p))
        if s <= 0:
            p[:] = 1.0 / 5.0
        else:
            p = p / s
        
        # Sanitize Q[5:17]: clamp to (1e-6, 1-1e-6)
        q = np.clip(arr[5:17], 1e-6, 1.0 - 1e-6)
        
        # Combine and return as list of floats
        result = np.concatenate([p, q]).astype(float)
        return [float(v) for v in result.tolist()]
    
    elif loss_func == "hitfirst":
        # HITFIRST: all values in [-1.0, 1.0]
        return [float(np.clip(float(v), -1.0, 1.0)) for v in embedding]
    
    else:
        # Unknown type: clip to [-1, 1] as fallback
        return [float(np.clip(float(v), -1.0, 1.0)) for v in embedding]


def validate_embedding(embedding: List[float], dim: int, loss_func: str = "binary") -> bool:
    """
    Validate that an embedding matches the expected format.
    
    Args:
        embedding: The embedding vector to validate
        dim: Expected dimension
        loss_func: Type of challenge ("binary" or "lbfgs")
    
    Returns:
        True if valid, False otherwise
    """
    if len(embedding) != dim:
        return False
    
    if loss_func == "binary":
        # All values should be in [-1.0, 1.0] (validator requirement)
        if not all(isinstance(v, (int, float)) for v in embedding):
            return False
        return all(-1.0 <= float(v) <= 1.0 for v in embedding)
    
    elif loss_func == "lbfgs":
        if dim != 17:
            return False
        
        # p[0..4] should be valid probability distribution
        p = embedding[0:5]
        if not all(0 < v < 1 for v in p):
            return False
        if abs(sum(p) - 1.0) > 1e-5:
            return False
        
        # Q values should be in (0, 1)
        q = embedding[5:17]
        if not all(0 < v < 1 for v in q):
            return False
        
        return True
    
    return False


def generate_embeddings_from_bullish_score_array(
    bullish_scores: List[float],
    eth_bullish_score: Optional[float] = None,
    btc_bullish_score: Optional[float] = None,
    confidences: Optional[Dict[str, float]] = None
) -> Dict[str, List[float]]:
    """
    Generate embeddings from an array of bullish scores.
    
    Maps bullish scores to challenges based on config.CHALLENGES:
    - ETH bullish score → ETH (dim=2, binary) and ETHLBFGS (dim=17, lbfgs)
    - BTC bullish score → BTCLBFGS (dim=17, lbfgs)
    - Array of 7 scores → EURUSD, GBPUSD, CADUSD, NZDUSD, CHFUSD, XAUUSD, XAGUSD (all dim=2, binary)
    
    Args:
        bullish_scores: Array of 7 bullish scores for forex/commodity pairs:
                       [EURUSD, GBPUSD, CADUSD, NZDUSD, CHFUSD, XAUUSD, XAGUSD]
        eth_bullish_score: Optional ETH bullish score. If None, uses first element of bullish_scores
        btc_bullish_score: Optional BTC bullish score. If None, uses 0.0
        confidences: Optional dictionary mapping ticker to confidence (0 to 1)
    
    Returns:
        Dictionary mapping ticker to embedding vector
    
    Example:
        >>> scores = [0.1, -0.2, 0.3, -0.1, 0.2, 0.15, -0.05]
        >>> embeddings = generate_embeddings_from_bullish_score_array(scores, eth_bullish_score=0.5, btc_bullish_score=0.3)
        >>> embeddings["ETH"]  # 2-dim binary embedding
        [0.5, 0.5]
        >>> embeddings["ETHLBFGS"]  # 17-dim LBFGS embedding
        [0.02, 0.14, 0.68, 0.14, 0.02, ...]
        >>> embeddings["BTCLBFGS"]  # 17-dim LBFGS embedding
        [0.02, 0.14, 0.68, 0.14, 0.02, ...]
        >>> embeddings["EURUSD"]  # 2-dim binary embedding
        [0.1, 0.1]
    """
    # Default mapping order for 7 forex/commodity pairs
    FOREX_TICKERS = ["EURUSD", "GBPUSD", "CADUSD", "NZDUSD", "CHFUSD", "XAUUSD", "XAGUSD"]
    
    # Normalize bullish_scores to list and ensure it has 7 elements
    if isinstance(bullish_scores, (int, float)):
        bullish_scores = [bullish_scores]
    
    bullish_scores = list(bullish_scores)
    
    # If bullish_scores has 8 elements, assume first is ETH
    if len(bullish_scores) == 8:
        if eth_bullish_score is None:
            eth_bullish_score = bullish_scores[0]
        bullish_scores = bullish_scores[1:]  # Remove ETH, keep 7
    
    # Ensure we have exactly 7 scores for forex pairs
    if len(bullish_scores) < 7:
        # Pad with zeros if needed
        bullish_scores = bullish_scores + [0.0] * (7 - len(bullish_scores))
    elif len(bullish_scores) > 7:
        # Truncate if too many
        bullish_scores = bullish_scores[:7]
    
    # Use first element as ETH if not provided
    if eth_bullish_score is None:
        eth_bullish_score = bullish_scores[0] if bullish_scores else 0.0
    
    # Default BTC score to 0.0 if not provided
    if btc_bullish_score is None:
        btc_bullish_score = 0.0
    
    # Normalize scores to [-1, 1] range (assuming they might be percentages)
    # If scores are already in [-1, 1], this won't change them
    eth_bullish_score = np.clip(eth_bullish_score, -1.0, 1.0)
    btc_bullish_score = np.clip(btc_bullish_score, -1.0, 1.0)
    bullish_scores = [np.clip(score, -1.0, 1.0) for score in bullish_scores]
    
    confidences = confidences or {}
    embeddings = {}
    
    # Generate embeddings for each challenge
    for challenge in config.CHALLENGES:
        ticker = challenge["ticker"]
        dim = challenge["dim"]
        loss_func = challenge.get("loss_func", "binary")
        price_key = challenge.get("price_key", ticker)
        
        # Determine which bullish_score to use
        if ticker == "ETH":
            # ETH binary challenge
            score = eth_bullish_score
        elif ticker == "ETHLBFGS":
            # ETH LBFGS challenge (uses ETH price)
            score = eth_bullish_score
        elif ticker == "BTCLBFGS":
            # BTC LBFGS challenge (uses BTC price)
            score = btc_bullish_score
        elif ticker in FOREX_TICKERS:
            # Forex/commodity binary challenges
            idx = FOREX_TICKERS.index(ticker)
            score = bullish_scores[idx] if idx < len(bullish_scores) else 0.0
        elif ticker == "ETHHITFIRST":
            # ETH HITFIRST challenge (uses ETH price)
            score = eth_bullish_score
        else:
            # Unknown challenge, use 0.0
            score = 0.0
        
        confidence = confidences.get(ticker, None)
        
        # Generate embedding based on dimension and loss function
        if dim == 2 and loss_func == "binary":
            embeddings[ticker] = bullish_score_to_binary_embedding(score, confidence)
        elif dim == 17 and loss_func == "lbfgs":
            embeddings[ticker] = bullish_score_to_lbfgs_embedding(score, confidence)
        elif dim == 3 and loss_func == "hitfirst":
            # HITFIRST: create 3-dim embedding [direction, confidence, magnitude]
            # Validators require all values in [-1.0, 1.0] range
            score_clipped = np.clip(score, -1.0, 1.0)
            if confidence is None:
                confidence = abs(score_clipped)
            else:
                confidence = np.clip(confidence, 0.0, 1.0)
            magnitude = abs(score_clipped)  # Already in [0, 1] since score is clipped
            
            # Map confidence and magnitude from [0, 1] to [-1, 1] for validator compatibility
            confidence_mapped = 2.0 * confidence - 1.0
            magnitude_mapped = 2.0 * magnitude - 1.0
            
            embeddings[ticker] = [
                float(np.clip(score_clipped, -1.0, 1.0)),
                float(np.clip(confidence_mapped, -1.0, 1.0)),
                float(np.clip(magnitude_mapped, -1.0, 1.0))
            ]
        else:
            # Fallback: create zero vector of appropriate dimension
            embeddings[ticker] = [0.0] * dim
        
        # Sanitize embedding to ensure validator compliance
        embeddings[ticker] = sanitize_embedding_for_validator(
            embeddings[ticker], dim, loss_func
        )
    
    return embeddings


def generate_embedding_array_from_bullish_scores(
    bullish_scores: List[float],
    eth_bullish_score: Optional[float] = None,
    btc_bullish_score: Optional[float] = None,
    confidences: Optional[Dict[str, float]] = None
) -> List[List[float]]:
    """
    Generate embeddings from bullish scores and return as an array in challenge order.
    
    This is a convenience wrapper around generate_embeddings_from_bullish_score_array()
    that returns embeddings as a list in the same order as config.CHALLENGES.
    
    Args:
        bullish_scores: Array of 7 bullish scores for forex/commodity pairs
        eth_bullish_score: Optional ETH bullish score
        btc_bullish_score: Optional BTC bullish score
        confidences: Optional dictionary mapping ticker to confidence (0 to 1)
    
    Returns:
        List of embedding vectors in the order of config.CHALLENGES
    
    Example:
        >>> scores = [0.1, -0.2, 0.3, -0.1, 0.2, 0.15, -0.05]
        >>> embeddings = generate_embedding_array_from_bullish_scores(scores, eth_bullish_score=0.5)
        >>> len(embeddings)  # Number of challenges
        11
        >>> len(embeddings[0])  # First embedding (ETH binary) dimension
        2
        >>> len(embeddings[2])  # Third embedding (ETHLBFGS) dimension
        17
    """
    embeddings_dict = generate_embeddings_from_bullish_score_array(
        bullish_scores, eth_bullish_score, btc_bullish_score, confidences
    )
    
    # Return embeddings in the order of config.CHALLENGES
    return [embeddings_dict.get(challenge["ticker"], [0.0] * challenge["dim"]) 
            for challenge in config.CHALLENGES]


def get_bullish_scores_from_script() -> Optional[List[float]]:
    """
    Get bullish scores array from bullish_score.py script.
    
    Returns:
        List of 9 bullish scores [ETH, BTC, EURUSD, GBPUSD, CADUSD, NZDUSD, CHFUSD, XAUUSD, XAGUSD]
        or None if the script fails
    """
    try:
        # Path to bullish_score.py in mantis_dataset_model folder
        script_path = Path(__file__).parent / "mantis_dataset_model" / "bullish_score.py"
        
        if not script_path.exists():
            print(f"Error: {script_path} not found", file=sys.stderr)
            return None
        
        # Run the script and capture JSON output
        result = subprocess.check_output(
            [sys.executable, str(script_path)],
            cwd=str(script_path.parent),
            text=True,
            stderr=subprocess.PIPE
        )
        
        # Parse JSON array
        scores = json.loads(result.strip())
        
        if not isinstance(scores, list):
            print(f"Error: Expected list, got {type(scores)}", file=sys.stderr)
            return None
        
        if len(scores) == 0:
            print(f"Warning: Got empty array from bullish_score.py. Make sure dependencies (torch, etc.) are installed.", file=sys.stderr)
            return None
        
        # bullish_score.py should return exactly 9 floats: [ETH, BTC, EURUSD, GBPUSD, CADUSD, NZDUSD, CHFUSD, XAUUSD, XAGUSD]
        if len(scores) != 9:
            print(f"Warning: Expected exactly 9 scores, got {len(scores)}. Array should be: [ETH, BTC, EURUSD, GBPUSD, CADUSD, NZDUSD, CHFUSD, XAUUSD, XAGUSD]", file=sys.stderr)
            # Still proceed if we have at least some scores, but warn
        
        return [float(s) for s in scores]
    
    except subprocess.CalledProcessError as e:
        print(f"Error running bullish_score.py: {e}", file=sys.stderr)
        if e.stderr:
            print(f"stderr: {e.stderr}", file=sys.stderr)
        print("Note: bullish_score.py requires torch and other dependencies. Make sure they are installed.", file=sys.stderr)
        return None
    except json.JSONDecodeError as e:
        print(f"Failed to parse JSON from bullish_score.py: {e}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        return None


def generate_embeddings_from_bullish_score_script(
    confidences: Optional[Dict[str, float]] = None
) -> Optional[Dict[str, List[float]]]:
    """
    Get bullish scores from bullish_score.py and generate embeddings.
    
    This function:
    1. Calls bullish_score.py to get 9 bullish scores [ETH, BTC, EURUSD, GBPUSD, CADUSD, NZDUSD, CHFUSD, XAUUSD, XAGUSD]
    2. Extracts ETH score (first element, index 0)
    3. Extracts BTC score (second element, index 1)
    4. Uses remaining 7 scores for forex/commodity pairs (indices 2-8)
    5. Generates embeddings for all challenges
    
    Args:
        confidences: Optional dictionary mapping ticker to confidence (0 to 1)
    
    Returns:
        Dictionary mapping ticker to embedding vector, or None if bullish_score.py fails
    
    Example:
        >>> embeddings = generate_embeddings_from_bullish_score_script()
        >>> embeddings["ETH"]  # 2-dim binary embedding
        [0.5, 0.5]
        >>> embeddings["BTCLBFGS"]  # 17-dim LBFGS embedding (uses BTC score from script)
        [0.02, 0.14, 0.68, 0.14, 0.02, ...]
    """
    # Get bullish scores from script
    # bullish_score.py returns exactly 9 floats: [ETH, BTC, EURUSD, GBPUSD, CADUSD, NZDUSD, CHFUSD, XAUUSD, XAGUSD]
    scores = get_bullish_scores_from_script()
    
    if scores is None:
        return None
    
    # Ensure we have exactly 9 scores (pad with zeros if needed)
    if len(scores) < 9:
        print(f"Warning: Only got {len(scores)} scores, padding with zeros to reach 9", file=sys.stderr)
        scores = scores + [0.0] * (9 - len(scores))
    elif len(scores) > 9:
        print(f"Warning: Got {len(scores)} scores, truncating to first 9", file=sys.stderr)
        scores = scores[:9]
    
    # Extract ETH score (first element, index 0)
    eth_bullish_score = scores[0]
    
    # Extract BTC score (second element, index 1)
    btc_bullish_score = scores[1]
    
    # Extract remaining 7 scores for forex/commodity pairs (indices 2-8)
    # Order: [EURUSD, GBPUSD, CADUSD, NZDUSD, CHFUSD, XAUUSD, XAGUSD]
    forex_scores = scores[2:9]
    
    # Record predictions for monitoring (if available)
    # Fetch current prices synchronously to record accurate predictions
    if MONITORING_AVAILABLE:
        try:
            monitor = get_monitor()
            ticker_map = ["ETH", "BTC", "EURUSD", "GBPUSD", "CADUSD", "NZDUSD", "CHFUSD", "XAUUSD", "XAGUSD"]
            
            # Fetch current prices synchronously (using requests for simplicity)
            try:
                import requests
                resp = requests.get(config.PRICE_DATA_URL, timeout=5)
                if resp.status_code == 200:
                    # Handle potential content-type issues
                    try:
                        data = resp.json()
                    except (ValueError, requests.exceptions.JSONDecodeError):
                        # If JSON parsing fails, try to parse text manually
                        import json
                        text = resp.text
                        if text and text.strip():
                            data = json.loads(text)
                        else:
                            data = {}
                    prices = data.get("prices", {}) or {}
                    
                    # Record predictions for each ticker
                    for i, ticker in enumerate(ticker_map):
                        if i >= len(scores):
                            continue
                        
                        bullish_score = scores[i]
                        
                        # Get current price
                        price_key = ticker
                        for challenge in config.CHALLENGES:
                            if challenge["ticker"] == ticker:
                                price_key = challenge.get("price_key", ticker)
                                break
                        
                        current_price = prices.get(price_key)
                        if current_price is None:
                            continue
                        
                        try:
                            current_price = float(current_price)
                            # Calculate predicted price from bullish_score
                            # bullish_score is price_change_percent (e.g., 0.5 = 0.5%)
                            # Normalize if needed (check if in [-1, 1] range or percentage)
                            if abs(bullish_score) > 1.0:
                                # Assume percentage format (e.g., 0.5 = 0.5%)
                                predicted_price = current_price * (1 + bullish_score / 100.0)
                                bullish_score_normalized = bullish_score / 100.0
                            else:
                                # Assume already normalized [-1, 1]
                                predicted_price = current_price * (1 + bullish_score)
                                bullish_score_normalized = bullish_score
                            
                            monitor.record_prediction(
                                ticker=ticker,
                                predicted_price=predicted_price,
                                current_price=current_price,
                                bullish_score=bullish_score_normalized
                            )
                        except (ValueError, TypeError, ZeroDivisionError):
                            pass
            except ImportError:
                # requests not available, skip recording
                pass
            except Exception:
                pass  # Silently fail if price fetch fails
        except Exception:
            pass  # Silently fail if monitoring unavailable
    
    # Generate embeddings
    return generate_embeddings_from_bullish_score_array(
        bullish_scores=forex_scores,
        eth_bullish_score=eth_bullish_score,
        btc_bullish_score=btc_bullish_score,
        confidences=confidences
    )


def main():
    """
    Main function to generate embeddings from bullish_score.py and output as JSON.
    """
    embeddings = generate_embeddings_from_bullish_score_script()
    
    if embeddings is None:
        print("Failed to generate embeddings", file=sys.stderr)
        sys.exit(1)
    
    # Output embeddings as JSON
    # Format: {"ETH": [...], "ETHLBFGS": [...], ...}
    print(json.dumps(embeddings, indent=2))


if __name__ == "__main__":
    main()

