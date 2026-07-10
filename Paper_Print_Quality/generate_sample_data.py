import numpy as np, pandas as pd
from pathlib import Path
np.random.seed(42)
n = 200

df = pd.DataFrame({
    "L": np.random.uniform(85, 98, n),
    "a": np.random.uniform(-2, 4, n),
    "b": np.random.uniform(-10, 5, n),
    "Whiteness": np.random.uniform(60, 140, n),
    "Yellowness (YI)": np.random.uniform(0, 20, n),
    "Brightness": np.random.uniform(0, 25, n),
    "Thickness": np.random.uniform(0, 1, n),
    "Gloss": np.random.uniform(10, 90, n),
})

for prefix, colors in [("DeltaE", ["Cyan","Magenta","Yellow","Black","Red","Green","Blue"]),
                        ("Chroma", ["Cyan","Magenta","Yellow","Black","Red","Green","Blue"])]:
    for c in colors:
        noise = np.random.normal(0, 0.5, n) + np.random.uniform(1, 5)
        df[f"{prefix}_{c}"] = (
            -0.05*df["L"] + 0.03*df["a"] + 0.02*df["b"] - 0.04*df["Whiteness"]
            + 0.06*df["Yellowness Index (YI)"] - 0.03*df["Brightness"]
            + 0.08*df["Thickness"] + 0.05*df["Gloss"] + noise
        )

df["GamutVolume"] = (
    -0.1*df["L"] + 0.05*df["a"] + 0.08*df["b"] - 0.07*df["Whiteness"]
    + 0.12*df["Yellowness Index (YI)"] - 0.05*df["Brightness"]
    + 0.15*df["Thickness"] + 0.1*df["Gloss"]
    + np.random.normal(0, 2, n) + np.random.uniform(100, 500)
)

out = Path("data/raw/data.xlsx")
out.parent.mkdir(parents=True, exist_ok=True)
df.to_excel(out, index=False)
print(f"Sample data: {out} ({len(df)} rows, {len(df.columns)} cols)")
