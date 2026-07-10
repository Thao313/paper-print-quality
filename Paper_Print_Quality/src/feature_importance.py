import pandas as pd
from . import config


def get_importance(model, feature_names):
    return dict(zip(feature_names, model.feature_importances_))


def print_importance(importance):
    sorted_imp = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    total = sum(sorted_imp.values())
    print(f"\n{'='*50}\nFEATURE IMPORTANCE\n{'='*50}")
    print(f"  {'Feature':<30} {'Importance':<10} {'%':<8}")
    print(f"  {'-'*30} {'-'*10} {'-'*8}")
    for feat, val in sorted_imp.items():
        pct = val / total * 100
        bar = "#" * int(val * 100)
        print(f"  {feat:<30} {val:<10.4f} {pct:<8.2f} {bar}")
    print('=' * 50)
    return sorted_imp


def save_importance(importance, target_name):
    df = pd.DataFrame(
        [(k, v, v/sum(importance.values())*100) for k, v in importance.items()],
        columns=["Feature", "Importance", "Percentage"]
    ).sort_values("Importance", ascending=False)
    df["Cumulative"] = df["Percentage"].cumsum().round(2)
    path = config.REPORTS_DIR / f"feature_importance_{target_name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[OK] Feature importance saved: {path.name}")


def analyze(importance):
    sorted_imp = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    total = sum(sorted_imp.values())
    top3 = list(sorted_imp.keys())[:3]
    print(f"\n{'='*50}\nANALYSIS\n{'='*50}")
    print(f"  Top 3 most influential paper properties:")
    for i, (f, v) in enumerate(sorted_imp.items(), 1):
        tag = " >>" if i <= 3 else "   "
        print(f"  {tag} {f}: {v/total*100:.2f}%")
    print(f"\n  => '{top3[0]}' has the greatest impact on print color quality")
    print(f"     among all paper properties studied.")
    print('=' * 50)
