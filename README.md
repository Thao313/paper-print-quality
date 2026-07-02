# Paper Print Quality - Random Forest Regression

Nghiên cứu ảnh hưởng của tính chất giấy đến chất lượng màu sắc tờ in bằng mô hình Random Forest Regression.

## Structure

```
├── data/raw/              # Input Excel file
├── data/processed/        # Cleaned data (auto)
├── src/
│   ├── config.py          # All configurable parameters
│   ├── data_loader.py     # Load & validate Excel
│   ├── preprocessing.py   # Missing, outlier, stats
│   ├── visualization.py   # All charts -> PNG
│   ├── train.py           # RF, GridSearch, CV
│   ├── evaluate.py        # MAE, RMSE, R2, MAPE
│   ├── feature_importance.py
│   └── predict.py         # Load model & predict
├── models/                # Saved .pkl files
├── results/figures/       # Charts
├── results/reports/       # CSV reports
├── main.py                # Pipeline entry point
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Place your Excel file at `data/raw/data.xlsx`.

```bash
# Full pipeline with default target
python main.py

# Specify target
python main.py --target DeltaE_Cyan
python main.py --target Chroma_Red
python main.py --target GamutVolume

# List available targets
python main.py --list-targets
```

## Data

### Input features (8)
L, a, b, Whiteness, Yellowness Index (YI), Brightness, Thickness, Gloss

### Output targets (15)
- DeltaE: Cyan, Magenta, Yellow, Black, Red, Green, Blue
- Chroma: Cyan, Magenta, Yellow, Black, Red, Green, Blue
- GamutVolume

## Output

- `data/processed/processed_data.csv` - cleaned data
- `results/figures/*.png` - 7 chart types
- `results/reports/` - metrics, feature importance, grid search results
- `models/RandomForest.pkl` + `scaler.pkl`

Configurable via `src/config.py`.
