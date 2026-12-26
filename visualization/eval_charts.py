"""Post-training evaluation tables and diagnostic Matplotlib figures."""

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from engine.contracts import (
    DataSplit,
    EvaluationReport,
    Leaderboard,
    ModelResult,
    ProblemType,
)
from engine.errors import InsufficientDataError

_TRAIN_COLOR = "#94A3B8"
_VAL_COLOR = "#2563EB"
_ADJUSTED_COLOR = "#0F766E"
_ACCENT_COLOR = "#DC2626"
_MUTED_COLOR = "#64748B"


def build_leaderboard_table(leaderboard: Leaderboard) -> pd.DataFrame:
    """Return a display-ready DataFrame ranking all trained candidate models."""
    rows: list[dict[str, object]] = []
    primary = leaderboard.primary_metric_name

    for rank, result in enumerate(leaderboard.results, start=1):
        row: dict[str, object] = {
            "rank": rank,
            "model_key": result.model_key,
            "model": result.display_name,
            "family": result.family,
            f"train_{primary}": round(float(result.train_score), 4),
            f"val_{primary}": round(float(result.val_score), 4),
            "overfit_gap": round(float(result.overfit_gap), 4),
            "adjusted_score": round(float(result.adjusted_score), 4),
            "fit_time_s": round(float(result.fit_time_seconds), 3),
        }
        for metric_name, metric_val in sorted(result.val_metrics.items()):
            if metric_name != primary:
                row[f"val_{metric_name}"] = round(float(metric_val), 4)
        rows.append(row)

    return pd.DataFrame(rows)


def plot_leaderboard(leaderboard: Leaderboard) -> Figure:
    """Plot Train, Validation, and Adjusted primary scores for every ranked model."""
    # Reverse so the #1 ranked model appears at the top of the horizontal bar chart.
    ordered = list(leaderboard.results)[::-1]
    labels = [r.display_name for r in ordered]
    train_scores = [float(r.train_score) for r in ordered]
    val_scores = [float(r.val_score) for r in ordered]
    adj_scores = [float(r.adjusted_score) for r in ordered]

    height = max(3.6, 1.05 * len(ordered) + 1.4)
    fig = _new_figure((8.8, height))
    ax = fig.add_subplot(1, 1, 1)

    y_pos = np.arange(len(ordered), dtype=float)
    bar_height = 0.25

    ax.barh(
        y_pos + bar_height,
        train_scores,
        height=bar_height,
        color=_TRAIN_COLOR,
        label="Train",
    )
    ax.barh(
        y_pos,
        val_scores,
        height=bar_height,
        color=_VAL_COLOR,
        label="Validation",
    )
    adj_bars = ax.barh(
        y_pos - bar_height,
        adj_scores,
        height=bar_height,
        color=_ADJUSTED_COLOR,
        label="Adjusted (Ranked)",
    )

    all_scores = [*train_scores, *val_scores, *adj_scores]
    min_score = min(all_scores)
    max_score = max(all_scores)
    span = max(0.1, max_score - min_score)
    pad = span * 0.18

    x_min = min(0.0, min_score - pad)
    x_max = max(0.0, max_score + pad)
    if np.isclose(x_min, x_max):
        x_max = x_min + 1.0

    ax.set_xlim(x_min, x_max)
    if min_score < 0.0:
        ax.axvline(0.0, color="#334155", linewidth=1.0, linestyle="-")

    for bar, score in zip(adj_bars, adj_scores, strict=True):
        offset = span * 0.02
        text_x = score + offset if score >= 0.0 else score - offset
        align = "left" if score >= 0.0 else "right"
        ax.text(
            text_x,
            bar.get_y() + bar.get_height() / 2.0,
            f"{score:.3f}",
            va="center",
            ha=align,
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel(f"Score ({leaderboard.primary_metric_name})")
    ax.set_title(f"Model Leaderboard Comparison ({leaderboard.primary_metric_name})")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return fig


def plot_feature_importances(
    evaluation_report: EvaluationReport, *, top_n: int = 15
) -> Figure:
    """Plot permutation feature importances with standard deviation error bars."""
    if top_n < 1:
        raise ValueError(f"top_n must be at least 1, got {top_n}.")

    items = list(evaluation_report.feature_importances[:top_n])
    if not items:
        return _message_figure(
            title=f"Feature Importance ({evaluation_report.display_name})",
            message="No feature importance scores are available for this model.",
        )

    items.reverse()
    labels = [item.feature_name for item in items]
    means = np.asarray([float(item.importance_mean) for item in items], dtype=float)
    stds = np.asarray([float(item.importance_std) for item in items], dtype=float)
    colors = [_VAL_COLOR if val > 0.0 else _MUTED_COLOR for val in means]

    height = max(3.4, 0.45 * len(items) + 1.3)
    fig = _new_figure((8.4, height))
    ax = fig.add_subplot(1, 1, 1)

    y_pos = np.arange(len(items), dtype=float)
    ax.barh(
        y_pos,
        means,
        xerr=stds,
        color=colors,
        alpha=0.88,
        capsize=3,
        ecolor="#334155",
    )
    ax.axvline(0.0, color="#334155", linewidth=1.0, linestyle="--", alpha=0.75)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel(f"Mean {evaluation_report.primary_metric_name} Decrease (±1 std)")
    ax.set_title(
        f"Permutation Feature Importance — {evaluation_report.display_name} (Top {len(items)})"
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return fig


def plot_confusion_matrix(
    evaluation_report: EvaluationReport, *, normalize: bool = False
) -> Figure:
    """Plot the holdout confusion matrix heatmap for a classification EvaluationReport."""
    cm = evaluation_report.confusion_matrix
    if cm is None:
        raise ValueError(
            "EvaluationReport does not contain a confusion matrix (classification only)."
        )

    counts = np.asarray(cm.matrix, dtype=int)
    labels = list(cm.labels)
    n = len(labels)

    if normalize:
        row_sums = counts.sum(axis=1, keepdims=True)
        display_matrix = np.divide(
            counts.astype(float),
            row_sums.astype(float),
            out=np.zeros_like(counts, dtype=float),
            where=row_sums != 0,
        )
        vmin, vmax = 0.0, 1.0
        colorbar_label = "Row Proportion"
        title_suffix = "Normalized"
    else:
        display_matrix = counts.astype(float)
        vmin, vmax = 0.0, float(max(1, int(counts.max())))
        colorbar_label = "Sample Count"
        title_suffix = "Counts"

    side = min(10.0, max(4.8, 0.72 * n + 2.4))
    fig = _new_figure((side, side * 0.88))
    ax = fig.add_subplot(1, 1, 1)

    image = ax.imshow(display_matrix, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label=colorbar_label)

    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(
        f"Confusion Matrix ({title_suffix}) — {evaluation_report.display_name}"
    )

    threshold = (vmin + vmax) / 2.0
    for row_idx in range(n):
        for col_idx in range(n):
            val = float(display_matrix[row_idx, col_idx])
            count = int(counts[row_idx, col_idx])
            text = f"{val:.1%}\n({count})" if normalize else f"{count}"
            color = "white" if val > threshold else "#0F172A"
            ax.text(
                col_idx,
                row_idx,
                text,
                ha="center",
                va="center",
                color=color,
                fontsize=9,
            )

    return fig


def plot_regression_diagnostics(best_model: ModelResult, split: DataSplit) -> Figure:
    """Plot Actual-vs-Predicted and Residuals-vs-Predicted diagnostics on the holdout split."""
    if best_model.problem_type != ProblemType.REGRESSION:
        raise ValueError(
            "plot_regression_diagnostics requires a regression ModelResult, "
            f"got {best_model.problem_type.value}."
        )
    if split.problem_type != ProblemType.REGRESSION:
        raise ValueError(
            "plot_regression_diagnostics requires a regression DataSplit, "
            f"got {split.problem_type.value}."
        )
    if len(split.X_test) == 0:
        raise InsufficientDataError(
            "Test split is empty; cannot plot regression diagnostics."
        )
    if len(split.X_test) != len(split.y_test):
        raise ValueError("X_test and y_test must have the same number of rows.")

    y_true = pd.to_numeric(split.y_test, errors="raise").to_numpy(dtype=float)
    y_pred = np.asarray(best_model.pipeline.predict(split.X_test.copy()), dtype=float)
    residuals = y_true - y_pred

    fig = _new_figure((10.5, 4.4))
    axes = fig.subplots(nrows=1, ncols=2)
    ax_pred, ax_res = axes[0], axes[1]

    # Panel 1: Actual vs. Predicted
    low = float(min(np.min(y_true), np.min(y_pred)))
    high = float(max(np.max(y_true), np.max(y_pred)))
    if np.isclose(low, high):
        low -= 1.0
        high += 1.0

    ax_pred.scatter(
        y_true, y_pred, color=_VAL_COLOR, alpha=0.75, edgecolors="white", linewidth=0.5
    )
    ax_pred.plot(
        [low, high],
        [low, high],
        color=_ACCENT_COLOR,
        linestyle="--",
        linewidth=1.4,
        label="Ideal (y = x)",
    )
    ax_pred.set_xlabel(f"Actual {split.target_col}")
    ax_pred.set_ylabel(f"Predicted {split.target_col}")
    ax_pred.set_title(f"Actual vs. Predicted — {best_model.display_name}")
    ax_pred.legend(frameon=False, fontsize=9)
    ax_pred.grid(linestyle="--", alpha=0.35)
    ax_pred.spines["top"].set_visible(False)
    ax_pred.spines["right"].set_visible(False)

    # Panel 2: Residuals vs. Predicted
    ax_res.scatter(
        y_pred,
        residuals,
        color=_ADJUSTED_COLOR,
        alpha=0.75,
        edgecolors="white",
        linewidth=0.5,
    )
    ax_res.axhline(0.0, color=_ACCENT_COLOR, linestyle="--", linewidth=1.4)
    ax_res.set_xlabel(f"Predicted {split.target_col}")
    ax_res.set_ylabel("Residual (Actual − Predicted)")
    ax_res.set_title("Residuals vs. Predicted (Holdout Test)")
    ax_res.grid(linestyle="--", alpha=0.35)
    ax_res.spines["top"].set_visible(False)
    ax_res.spines["right"].set_visible(False)

    return fig


def _new_figure(figsize: tuple[float, float]) -> Figure:
    fig = Figure(figsize=figsize, layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def _message_figure(*, title: str, message: str) -> Figure:
    fig = _new_figure((7.5, 3.0))
    ax = fig.add_subplot(1, 1, 1)
    ax.axis("off")
    ax.set_title(title)
    ax.text(
        0.5, 0.5, message, ha="center", va="center", fontsize=11, color=_MUTED_COLOR
    )
    return fig
