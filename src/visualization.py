import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from . import config

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150})
sns.set_style("whitegrid")


def _save(name):
    path = config.FIGURES_DIR / name
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Figure: {path}")


def correlation_heatmap(df, cols=None):
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, ax=ax)
    ax.set_title("Correlation Heatmap", fontweight="bold")
    fig.tight_layout()
    _save("correlation_heatmap.png")


def distribution_plots(df, cols):
    n = len(cols)
    r, c = int(np.ceil(n / 3)), min(n, 3)
    fig, axes = plt.subplots(r, c, figsize=(5*c, 4*r))
    axes = axes.flatten() if r > 1 else (axes if c > 1 else [axes])
    for i, col in enumerate(cols):
        axes[i].hist(df[col].dropna(), bins=30, edgecolor="black")
        axes[i].set_title(col, fontsize=10)
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])
    fig.suptitle("Distributions", fontweight="bold")
    fig.tight_layout()
    _save("distribution_plots.png")


def boxplot(df, cols):
    n = len(cols)
    r, c = int(np.ceil(n / 4)), min(n, 4)
    fig, axes = plt.subplots(r, c, figsize=(5*c, 4*r))
    axes = axes.flatten() if r > 1 else (axes if c > 1 else [axes])
    for i, col in enumerate(cols):
        axes[i].boxplot(df[col].dropna())
        axes[i].set_title(col, fontsize=10)
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])
    fig.suptitle("Boxplots", fontweight="bold")
    fig.tight_layout()
    _save("boxplot.png")


def scatter_plots(df, features, target):
    n = len(features)
    r, c = int(np.ceil(n / 3)), min(n, 3)
    fig, axes = plt.subplots(r, c, figsize=(5*c, 4*r))
    axes = axes.flatten() if r > 1 else (axes if c > 1 else [axes])
    for i, feat in enumerate(features):
        axes[i].scatter(df[feat], df[target], alpha=0.5, s=15)
        axes[i].set_xlabel(feat)
        axes[i].set_ylabel(target)
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])
    fig.suptitle(f"Scatter: Features vs {target}", fontweight="bold")
    fig.tight_layout()
    _save("scatter_plots.png")


def feature_importance_plot(importance, title="Feature Importance"):
    sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    feats, scores = zip(*sorted_items)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(feats)))
    ax.barh(range(len(feats)), scores, color=colors[::-1])
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats)
    ax.invert_yaxis()
    ax.set_xlabel("Importance")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    _save("feature_importance.png")


def actual_vs_predicted(y_true, y_pred, title="Actual vs Predicted"):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_true, y_pred, alpha=0.6, edgecolors="k", linewidth=0.5)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=2, label="Perfect")
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
    ax.set_title(title, fontweight="bold"); ax.legend()
    ax.set_aspect("equal")
    fig.tight_layout()
    _save("actual_vs_predicted.png")


def residual_plot(y_true, y_pred, title="Residual Analysis"):
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(y_pred, residuals, alpha=0.6, edgecolors="k")
    axes[0].axhline(0, color="r", ls="--")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Predicted")
    axes[1].hist(residuals, bins=30, edgecolor="black")
    axes[1].set_xlabel("Residuals"); axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    _save("residual_plot.png")
