"""Pre-training exploratory data analysis tables and Matplotlib figures."""

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from engine.contracts import DataReport, ProblemType
from engine.errors import SchemaError

_PRIMARY_COLOR = "#2563EB"
_SECONDARY_COLOR = "#0F766E"
_ACCENT_COLOR = "#DC2626"
_MUTED_COLOR = "#64748B"


def build_column_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Return a non-mutating overview table of dtypes, missingness, and unique counts."""
    n_rows = len(table)
    rows: list[dict[str, object]] = []

    for col in table.columns:
        series = table[col]
        missing_count = int(series.isna().sum())
        non_null = n_rows - missing_count
        missing_pct = round((missing_count / n_rows) * 100.0, 2) if n_rows > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))
        rows.append(
            {
                "column": str(col),
                "dtype": str(series.dtype),
                "non_null": non_null,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "unique_count": unique_count,
            }
        )

    return pd.DataFrame(rows)


def plot_missing_values(data_report: DataReport, *, top_n: int = 20) -> Figure:
    """Plot a horizontal bar chart of columns with missing values from a DataReport."""
    if top_n < 1:
        raise ValueError(f"top_n must be at least 1, got {top_n}.")

    missing_items = sorted(
        (
            (str(col), float(ratio) * 100.0)
            for col, ratio in data_report.missing_ratio_by_column.items()
            if ratio > 0.0
        ),
        key=lambda item: (-item[1], item[0]),
    )[:top_n]

    if not missing_items:
        return _message_figure(
            title="Missing Values Overview",
            message="No missing values were detected in this dataset.",
        )

    # Reverse so the column with the highest missing percentage appears at the top.
    missing_items.reverse()
    labels = [col for col, _ in missing_items]
    values = [pct for _, pct in missing_items]

    height = max(3.2, 0.42 * len(labels) + 1.2)
    fig = _new_figure((8.0, height))
    ax = fig.add_subplot(1, 1, 1)

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=_PRIMARY_COLOR, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Missing Values (%)")
    ax.set_title(f"Missing Values by Column (Top {len(labels)})")
    ax.set_xlim(0.0, min(105.0, max(values) * 1.18 + 2.0))
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, pct in zip(bars, values, strict=True):
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.1f}%",
            va="center",
            fontsize=9,
        )

    return fig


def plot_column_distribution(
    table: pd.DataFrame,
    column: str,
    *,
    problem_type: ProblemType | None = None,
    max_categories: int = 15,
) -> Figure:
    """Plot the distribution of a feature or target column without mutating table."""
    if column not in table.columns:
        raise SchemaError(f"Column '{column}' was not found in the dataset.")
    if max_categories < 1:
        raise ValueError(f"max_categories must be at least 1, got {max_categories}.")

    series = table[column]
    valid = series.dropna()
    if len(valid) == 0:
        return _message_figure(
            title=f"Distribution: {column}",
            message=f"Column '{column}' contains only missing values.",
        )

    treat_as_categorical = problem_type == ProblemType.CLASSIFICATION or not (
        pd.api.types.is_numeric_dtype(valid) and not pd.api.types.is_bool_dtype(valid)
    )

    if treat_as_categorical:
        return _plot_categorical_distribution(
            valid, column=column, max_categories=max_categories
        )

    return _plot_numeric_distribution(valid, column=column)


def plot_numeric_correlation(table: pd.DataFrame, *, max_columns: int = 15) -> Figure:
    """Plot a Pearson correlation heatmap for non-constant numeric columns."""
    if max_columns < 2:
        raise ValueError(f"max_columns must be at least 2, got {max_columns}.")

    numeric_cols: list[str] = []
    variances: dict[str, float] = {}
    for col in table.columns:
        series = table[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        ):
            vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 2:
                var = float(np.var(vals))
                if var > 0.0:
                    col_name = str(col)
                    numeric_cols.append(col_name)
                    variances[col_name] = var

    if len(numeric_cols) < 2:
        return _message_figure(
            title="Numeric Feature Correlation",
            message="At least 2 non-constant numeric columns are required for a correlation matrix.",
        )

    if len(numeric_cols) > max_columns:
        numeric_cols = sorted(numeric_cols, key=lambda c: (-variances[c], c))[
            :max_columns
        ]

    numeric_frame = table.loc[:, numeric_cols].apply(pd.to_numeric, errors="coerce")
    corr = numeric_frame.corr().fillna(0.0)
    matrix = corr.to_numpy(dtype=float)

    n = len(numeric_cols)
    side = min(11.0, max(5.2, 0.58 * n + 2.2))
    fig = _new_figure((side, side * 0.88))
    ax = fig.add_subplot(1, 1, 1)

    image = ax.imshow(matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")

    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(numeric_cols, fontsize=9)
    ax.set_title("Numeric Correlation Matrix")

    if n <= 12:
        for row_idx in range(n):
            for col_idx in range(n):
                val = matrix[row_idx, col_idx]
                text_color = "white" if abs(val) > 0.6 else "#0F172A"
                ax.text(
                    col_idx,
                    row_idx,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                )

    return fig


def _plot_numeric_distribution(valid: pd.Series, *, column: str) -> Figure:
    values = pd.to_numeric(valid, errors="coerce").dropna().to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return _message_figure(
            title=f"Distribution: {column}",
            message=f"Column '{column}' has no finite numeric values.",
        )

    fig = _new_figure((8.0, 4.8))
    axes = fig.subplots(
        nrows=2,
        ncols=1,
        sharex=True,
        gridspec_kw={"height_ratios": [3.5, 1.0]},
    )
    ax_hist, ax_box = axes[0], axes[1]

    span = float(np.ptp(values))
    bins = 1 if np.isclose(span, 0.0) else min(30, max(5, int(np.sqrt(len(values)))))
    ax_hist.hist(values, bins=bins, color=_PRIMARY_COLOR, alpha=0.82, edgecolor="white")

    mean_val = float(np.mean(values))
    median_val = float(np.median(values))
    ax_hist.axvline(
        mean_val,
        color=_ACCENT_COLOR,
        linestyle="--",
        linewidth=1.5,
        label=f"Mean: {mean_val:.3g}",
    )
    ax_hist.axvline(
        median_val,
        color=_SECONDARY_COLOR,
        linestyle="-",
        linewidth=1.5,
        label=f"Median: {median_val:.3g}",
    )
    ax_hist.set_ylabel("Count")
    ax_hist.set_title(f"Numeric Distribution: {column} (n={len(values)})")
    ax_hist.legend(frameon=False, fontsize=9)
    ax_hist.grid(axis="y", linestyle="--", alpha=0.35)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)

    ax_box.boxplot(
        values,
        orientation="horizontal",
        patch_artist=True,
        boxprops={"facecolor": _PRIMARY_COLOR, "alpha": 0.45},
        medianprops={"color": _SECONDARY_COLOR, "linewidth": 1.8},
    )
    ax_box.set_yticks([])
    ax_box.set_xlabel(column)
    ax_box.spines["top"].set_visible(False)
    ax_box.spines["right"].set_visible(False)
    ax_box.spines["left"].set_visible(False)

    return fig


def _plot_categorical_distribution(
    valid: pd.Series, *, column: str, max_categories: int
) -> Figure:
    counts = valid.astype(str).value_counts()
    total = int(counts.sum())

    if len(counts) > max_categories:
        top_counts = counts.iloc[:max_categories]
        other_count = int(counts.iloc[max_categories:].sum())
        hidden_categories = len(counts) - max_categories
        labels = [*top_counts.index.tolist(), f"Other ({hidden_categories} more)"]
        values = [*top_counts.to_numpy(dtype=int).tolist(), other_count]
    else:
        labels = counts.index.tolist()
        values = counts.to_numpy(dtype=int).tolist()

    labels.reverse()
    values.reverse()

    height = max(3.4, 0.42 * len(labels) + 1.2)
    fig = _new_figure((8.0, height))
    ax = fig.add_subplot(1, 1, 1)

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=_SECONDARY_COLOR, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Count")
    ax.set_title(f"Category Distribution: {column} (n={total}, unique={len(counts)})")
    ax.set_xlim(0.0, max(values) * 1.22 + 1.0)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, count in zip(bars, values, strict=True):
        pct = (count / total) * 100.0
        ax.text(
            bar.get_width() + max(values) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{count} ({pct:.1f}%)",
            va="center",
            fontsize=9,
        )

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
