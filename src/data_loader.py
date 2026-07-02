import pandas as pd
from pathlib import Path
from . import config


def load_excel(file_path: str | Path, sheet_name=0) -> pd.DataFrame:
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    print(f"[OK] Loaded: {file_path.name} ({len(df)} rows, {len(df.columns)} cols)")
    return df


def validate_columns(df: pd.DataFrame, required_cols: list[str]) -> list[str]:
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"[WARN] Missing columns: {missing}")
    else:
        print(f"[OK] All {len(required_cols)} input columns present")
    return missing


def get_available_targets(df: pd.DataFrame) -> list[str]:
    return [v for k, v in config.TARGET_OPTIONS.items() if v in df.columns]


def data_summary(df: pd.DataFrame):
    info = {
        "rows": len(df), "cols": len(df.columns),
        "duplicates": df.duplicated().sum(),
        "missing": {c: int(df[c].isnull().sum()) for c in df.columns},
        "missing_pct": {c: round(df[c].isnull().sum() / len(df) * 100, 2) for c in df.columns},
    }
    return info


def print_summary(info: dict):
    print(f"\n{'='*50}\nDATA SUMMARY\n{'='*50}")
    print(f"  Rows: {info['rows']}, Cols: {info['cols']}, Duplicates: {info['duplicates']}")
    has_missing = any(v > 0 for v in info['missing'].values())
    if has_missing:
        print(f"  Missing values:")
        for c, v in info['missing'].items():
            if v > 0:
                print(f"    {c}: {v} ({info['missing_pct'][c]}%)")
    else:
        print(f"  Missing values: None")
    print('=' * 50)
