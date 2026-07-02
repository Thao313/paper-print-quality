import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from . import config


def evaluate(y_true, y_pred, target_name="Target"):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.sum() > 0 else np.nan

    print(f"\n{'='*50}\nEVALUATION: {target_name}\n{'='*50}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R2:   {r2:.4f}")
    if not np.isnan(mape):
        print(f"  MAPE: {mape:.2f}%")
    print('=' * 50)

    return {"target": target_name, "MAE": round(mae, 4), "RMSE": round(rmse, 4),
            "R2": round(r2, 4), "MAPE": round(mape, 2) if not np.isnan(mape) else "N/A"}


def save_report(results, cv_scores=None):
    lines = [f"{'='*50}", f"EVALUATION REPORT", f"Target: {results['target']}", f"{'='*50}"]
    for k in ["MAE", "RMSE", "R2", "MAPE"]:
        lines.append(f"{k}: {results[k]}")
    if cv_scores is not None:
        lines.append(f"\nCV ({config.CV_FOLDS}-fold): Mean R2={cv_scores.mean():.4f}, Std={cv_scores.std():.4f}")
    lines.append('=' * 50)
    path = config.REPORTS_DIR / "evaluation_report.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] Report: {path}")
