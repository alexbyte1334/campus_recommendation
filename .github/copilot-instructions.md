# Campus Recommendation System Guidelines

## Code Style
- Use Python 3.x with type hints where beneficial
- Follow PEP 8 conventions for naming and formatting
- Reference existing scripts (e.g., [scripts/05_train_twotower.py](scripts/05_train_twotower.py)) for PyTorch model structure and training loops

## Architecture
This is a student spending recommendation system with a sequential data processing pipeline:
- **Data Layer**: Raw CSV → feature engineering → train/val/test splits
- **Model Layer**: Three approaches (baseline popularity/LR, two-tower neural network, contrastive learning enhanced)
- **Evaluation**: Ranking metrics (NDCG@3) and classification metrics (AUC)

Key components:
- User features: Demographics + financial aggregates (13 features)
- Item features: 8 discretionary spending categories
- Interactions: Binary labels for top-3 vs bottom-2 items per user

## Build and Test
Install dependencies: `pip install torch pandas scikit-learn numpy`

Run full pipeline sequentially:
```bash
python scripts/02_build_dataset.py       # Build features from raw data
python scripts/03_split_dataset.py       # User-level train/val/test split
python scripts/04_train_baseline.py      # Train popularity + logistic regression
python scripts/05_train_twotower.py      # Train two-tower neural network
python scripts/06_train_twotower_cl.py   # Train contrastive learning enhanced model
```

Check results in `output/metrics/` and `output/predictions/`

## Conventions
- **Data Leakage Prevention**: Use only "safe" user features (demographics + aggregates); exclude item-specific spending amounts
- **Device Management**: Auto-detect GPU (MPS → CUDA → CPU); prefer GPU for training speed
- **Evaluation**: Focus on NDCG@3 for ranking quality; calculate per-user metrics
- **Model Saving**: Save best model by validation NDCG@3, not final epoch
- **Preprocessing**: Fit scalers/encoders on train set only; save preprocessors for inference reproducibility