## Model Accuracy Improvement Guide

### Priority 1: Feature Engineering ⭐⭐⭐⭐⭐

**Impact**: **HIGH** - Can improve AUC by 0.05-0.15

#### Technical Indicators
Add these features to your LSTM models:

```python
# Add to dataset generation scripts
def add_technical_indicators(prices):
    """
    Add technical indicators to price data.
    Returns: (prices, indicators) where indicators shape is (len(prices), n_features)
    """
    import pandas as pd
    import numpy as np
    
    df = pd.DataFrame({'close': prices})
    
    # Moving averages
    df['sma_20'] = df['close'].rolling(20).mean()
    df['sma_50'] = df['close'].rolling(50).mean()
    df['ema_12'] = df['close'].ewm(span=12).mean()
    df['ema_26'] = df['close'].ewm(span=26).mean()
    
    # RSI (Relative Strength Index)
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # MACD
    df['macd'] = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # Bollinger Bands
    df['bb_middle'] = df['close'].rolling(20).mean()
    bb_std = df['close'].rolling(20).std()
    df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
    df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
    
    # Volume indicators (if available)
    # df['volume_sma'] = df['volume'].rolling(20).mean()
    # df['volume_ratio'] = df['volume'] / df['volume_sma']
    
    # Price changes
    df['returns'] = df['close'].pct_change()
    df['volatility'] = df['returns'].rolling(20).std()
    
    # Fill NaN values
    df = df.fillna(method='bfill').fillna(0)
    
    # Select indicator columns
    indicator_cols = ['sma_20', 'sma_50', 'rsi', 'macd', 'macd_signal', 
                      'bb_width', 'volatility']
    indicators = df[indicator_cols].values
    
    return prices, indicators
```

**Implementation**:
1. Modify `0_btcusd_dataset.py`, `0_ethusd_dataset.py`, etc. to include indicators
2. Update LSTM model to accept multiple features (change `input_size=1` to `input_size=n_features`)
3. Retrain models with new features

---

### Priority 2: Model Architecture Improvements ⭐⭐⭐⭐

**Impact**: **MEDIUM-HIGH** - Can improve AUC by 0.03-0.10

#### Option A: Attention Mechanism
```python
class AttentionLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=256, num_layers=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, bidirectional=True)
        self.attention = nn.MultiheadAttention(hidden_size * 2, num_heads=8)
        self.fc = nn.Linear(hidden_size * 2, 1)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)  # (batch, seq, hidden*2)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        return self.fc(attn_out[:, -1, :])
```

#### Option B: Transformer Architecture
```python
class PriceTransformer(nn.Module):
    def __init__(self, input_size=1, d_model=256, nhead=8, num_layers=4):
        super().__init__()
        self.embedding = nn.Linear(input_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=1024)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, 1)
    
    def forward(self, x):
        # x: (batch, seq, features)
        x = self.embedding(x)  # (batch, seq, d_model)
        x = x.transpose(0, 1)  # (seq, batch, d_model)
        x = self.transformer(x)
        return self.fc(x[-1])  # Use last timestep
```

#### Option C: Ensemble Methods
```python
# Train multiple models and average predictions
class EnsemblePredictor:
    def __init__(self, model_paths):
        self.models = [load_model(path) for path in model_paths]
    
    def predict(self, x):
        predictions = [model(x) for model in self.models]
        return torch.stack(predictions).mean(dim=0)
```

---

### Priority 3: Data Quality Improvements ⭐⭐⭐⭐

**Impact**: **MEDIUM-HIGH** - Can improve AUC by 0.02-0.08

#### A. More Training Data
- **Current**: 5 days of 1-minute data (7200 points)
- **Improvement**: Use 30+ days of data
- **Benefit**: Better generalization, less overfitting

#### B. Data Augmentation
```python
def augment_data(prices, n_augment=5):
    """Create augmented versions of price data."""
    augmented = []
    for _ in range(n_augment):
        # Add small random noise
        noise = np.random.normal(0, 0.001, len(prices))
        aug_prices = prices * (1 + noise)
        augmented.append(aug_prices)
    return augmented
```

#### C. Outlier Handling
```python
def remove_outliers(prices, threshold=3):
    """Remove extreme outliers using Z-score."""
    z_scores = np.abs((prices - np.mean(prices)) / np.std(prices))
    return prices[z_scores < threshold]
```

#### D. Market Regime Detection
```python
def detect_market_regime(prices):
    """Detect bull/bear/sideways markets."""
    returns = np.diff(prices) / prices[:-1]
    volatility = np.std(returns)
    trend = np.mean(returns)
    
    if trend > 0.001 and volatility < 0.02:
        return "bull"
    elif trend < -0.001 and volatility < 0.02:
        return "bear"
    else:
        return "sideways"
```

---

### Priority 4: Hyperparameter Optimization ⭐⭐⭐

**Impact**: **MEDIUM** - Can improve AUC by 0.01-0.05

#### Use Optuna or Grid Search
```python
import optuna

def objective(trial):
    # Suggest hyperparameters
    hidden_size = trial.suggest_int('hidden_size', 128, 512)
    num_layers = trial.suggest_int('num_layers', 2, 5)
    learning_rate = trial.suggest_loguniform('learning_rate', 1e-5, 1e-2)
    dropout = trial.suggest_uniform('dropout', 0.1, 0.5)
    
    # Train model
    model = ETHLSTMModel(hidden_size=hidden_size, num_layers=num_layers, dropout=dropout)
    train_model(model, train_data, val_data, learning_rate=learning_rate)
    
    # Evaluate
    val_loss = evaluate_model(model, val_data)
    return val_loss

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50)
best_params = study.best_params
```

#### Key Hyperparameters to Tune:
- `hidden_size`: 128-512 (try 256, 384, 512)
- `num_layers`: 2-5 (try 3, 4)
- `learning_rate`: 1e-5 to 1e-2 (try 1e-3, 5e-4)
- `dropout`: 0.1-0.5 (try 0.2, 0.3)
- `batch_size`: 16-64 (try 32, 64)
- `sequence_length`: Try 3600, 7200, 14400 (3, 5, 10 days)

---

### Priority 5: Training Strategy Improvements ⭐⭐⭐

**Impact**: **MEDIUM** - Can improve AUC by 0.01-0.04

#### A. Learning Rate Scheduling
```python
# In train_model function
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=10, verbose=True
)

# In training loop
scheduler.step(val_loss)
```

#### B. Early Stopping with Best Model
```python
# Already implemented, but ensure it's working correctly
if val_loss < best_val_loss:
    best_val_loss = val_loss
    torch.save(model.state_dict(), 'best_model.pt')
    patience_counter = 0
else:
    patience_counter += 1
    if patience_counter >= early_stopping_patience:
        break
```

#### C. Cross-Validation
```python
def cross_validate(data, n_folds=5):
    """K-fold cross-validation."""
    fold_size = len(data) // n_folds
    scores = []
    
    for i in range(n_folds):
        val_start = i * fold_size
        val_end = (i + 1) * fold_size
        
        val_data = data[val_start:val_end]
        train_data = data[:val_start] + data[val_end:]
        
        model = train_model(train_data, val_data)
        score = evaluate_model(model, val_data)
        scores.append(score)
    
    return np.mean(scores), np.std(scores)
```

#### D. Weighted Loss for Imbalanced Data
```python
# If price movements are imbalanced (more ups than downs)
class_weights = torch.tensor([1.0, 2.0])  # Weight down movements more
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

---

### Priority 6: External Data Sources ⭐⭐

**Impact**: **LOW-MEDIUM** - Can improve AUC by 0.01-0.03

#### A. Market Sentiment
- Twitter/X sentiment analysis
- News sentiment (using NLP APIs)
- Reddit sentiment (r/cryptocurrency, r/ethtrader)

#### B. On-Chain Metrics (for crypto)
- Exchange flows
- Whale movements
- Network activity
- Mining metrics

#### C. Macro Indicators
- DXY (Dollar Index) for forex
- Gold prices for XAUUSD
- Interest rates
- Economic calendar events

---

### Priority 7: Post-Processing & Calibration ⭐⭐

**Impact**: **LOW-MEDIUM** - Can improve embedding quality

#### A. Prediction Calibration
```python
def calibrate_predictions(predictions, actuals):
    """Calibrate predictions using Platt scaling or isotonic regression."""
    from sklearn.calibration import CalibratedClassifierCV
    
    # Use calibration to improve probability estimates
    calibrated = CalibratedClassifierCV(base_model, method='isotonic')
    calibrated.fit(predictions, actuals)
    return calibrated
```

#### B. Confidence Adjustment Based on Volatility
```python
def adjust_confidence_by_volatility(bullish_score, volatility):
    """Reduce confidence in high volatility periods."""
    if volatility > 0.05:  # High volatility
        confidence_multiplier = 0.7
    elif volatility < 0.01:  # Low volatility
        confidence_multiplier = 1.1
    else:
        confidence_multiplier = 1.0
    
    return confidence * confidence_multiplier
```

---

## Implementation Roadmap

### Phase 1: Quick Wins (1-2 days)
1. ✅ Fix `bullish_score.py` order handling
2. ✅ Fix async monitoring
3. ✅ Add retry logic
4. ✅ Add technical indicators (RSI, MACD, SMA)

### Phase 2: Model Improvements (3-5 days)
1. Retrain models with technical indicators
2. Hyperparameter optimization
3. Ensemble methods (train 3-5 models, average)

### Phase 3: Advanced Features (1-2 weeks)
1. Attention mechanism or Transformer
2. External data sources
3. Market regime detection
4. Advanced calibration

---

## Expected Results

### Current Baseline
- **AUC**: ~0.50-0.55 (unknown, needs measurement)
- **Incentive Potential**: Low-Medium

### After Phase 1 (Quick Wins)
- **AUC**: ~0.55-0.60
- **Incentive Potential**: Medium

### After Phase 2 (Model Improvements)
- **AUC**: ~0.60-0.65
- **Incentive Potential**: Medium-High

### After Phase 3 (Advanced Features)
- **AUC**: ~0.65-0.70+
- **Incentive Potential**: High

---

## Monitoring & Validation

1. **Track Metrics**: Use `prediction_monitor.py` to track AUC over time
2. **A/B Testing**: Compare old vs new models
3. **Backtesting**: Test on historical data before deploying
4. **Live Monitoring**: Watch salience scores on-chain

---

## Conclusion

The miner code is **operationally correct** with minor edge cases to fix. Focus on **model accuracy improvements** for maximum incentive gains:

1. **Start with technical indicators** (biggest impact, easiest)
2. **Optimize hyperparameters** (medium impact, moderate effort)
3. **Try ensemble methods** (good impact, low risk)
4. **Consider architecture upgrades** (high impact, high effort)

**Key Takeaway**: Model quality (AUC) is the primary driver of incentives. Code correctness is already good - focus on prediction accuracy!

