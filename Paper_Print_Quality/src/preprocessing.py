import pandas as pd
import numpy as np
from . import config


def handle_missing(df: pd.DataFrame, strategy="median") -> pd.DataFrame:
    df = df.copy()
    missing_cols = [c for c in df.columns if df[c].isnull().any()]
    if not missing_cols:
        print("[OK] No missing values")
        return df
    print(f"[INFO] Handling missing: {missing_cols}")
    for col in missing_cols:
        val = df[col].median() if strategy == "median" else df[col].mean()
        df[col] = df[col].fillna(val)
        print(f"    {col} <- {strategy}({val:.4f})")
    return df


def detect_outliers(df: pd.DataFrame, cols: list[str] = None) -> dict:
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
    result = {}
    for col in cols:
        if col not in df.columns:
            continue
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo = Q1 - config.OUTLIER_IQR_MULTIPLIER * IQR
        hi = Q3 + config.OUTLIER_IQR_MULTIPLIER * IQR
        outliers = df[(df[col] < lo) | (df[col] > hi)]
        result[col] = {"count": len(outliers), "pct": round(len(outliers)/len(df)*100, 2)}
    return result


def print_outliers(info: dict):
    print(f"\n{'='*50}\nOUTLIER DETECTION (IQR)\n{'='*50}")
    found = False
    for col, v in info.items():
        if v["count"] > 0:
            found = True
            print(f"  {col}: {v['count']} ({v['pct']}%)")
    if not found:
        print("  No outliers detected")
    print('=' * 50)


def describe_data(df: pd.DataFrame) -> pd.DataFrame:
    desc = df.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
    desc["skew"] = df.skew(numeric_only=True)
    desc["kurtosis"] = df.kurtosis(numeric_only=True)
    return desc


def save_processed(df: pd.DataFrame, filename="processed_data.csv"):
    path = config.DATA_PROCESSED_DIR / filename
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved: {path}")
