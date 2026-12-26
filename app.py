"""Streamlit web interface for the leak-free AutoML engine."""

import csv
import hashlib
import io
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
import streamlit as st

from engine.artifacts import (
    build_artifact,
    export_artifact_bytes,
    load_artifact_bytes,
    predict_with_artifact,
)
from engine.contracts import AutoMLRunResult, ModelArtifact, ProblemType, TuningReport
from engine.errors import DataReadError, EngineError
from engine.ingestion.problem_inferrer import infer_problem
from engine.ingestion.reader import read_table
from engine.ingestion.schema_guard import inspect_table, validate_target
from engine.modeling.model_catalog import get_models_for_task
from engine.orchestrator import run_automl_from_table
from settings.defaults import AutoMLConfig
from visualization.eda_charts import (
    build_column_summary,
    plot_column_distribution,
    plot_missing_values,
    plot_numeric_correlation,
)
from visualization.eval_charts import (
    build_leaderboard_table,
    plot_confusion_matrix,
    plot_feature_importances,
    plot_leaderboard,
    plot_regression_diagnostics,
)

_STAGE_LABELS: dict[str, str] = {
    "reading": "Reading uploaded file...",
    "inspecting": "Inspecting schema and inferring task...",
    "cleaning": "Cleaning rows and columns...",
    "splitting": "Splitting into 64 / 16 / 20 train-val-test sets...",
    "preprocessing": "Building train-only feature preprocessor...",
    "training": "Training baseline candidate models...",
    "tuning": "Tuning top-K models with cross-validation...",
    "evaluating": "Running final holdout evaluation and feature importance...",
    "completed": "AutoML run completed.",
}


def read_prediction_table(data: bytes, filename: str) -> pd.DataFrame:
    """Read a CSV or XLSX file for batch inference (allows 1+ rows)."""
    if not data:
        raise DataReadError("Uploaded prediction file is empty.")

    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        text = _decode_csv_bytes(data)
        delimiter = _detect_csv_delimiter(text)
        try:
            return pd.read_csv(io.StringIO(text), sep=delimiter)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
            raise DataReadError(
                f"Could not parse prediction CSV '{filename}': {exc}"
            ) from exc

    if suffix == ".xlsx":
        try:
            return pd.read_excel(io.BytesIO(data), engine="openpyxl")
        except (ValueError, OSError, BadZipFile) as exc:
            raise DataReadError(
                f"Could not read prediction Excel file '{filename}': {exc}"
            ) from exc

    raise DataReadError(
        f"Unsupported file format '{suffix or 'unknown'}'. Please upload a .csv or .xlsx file."
    )


def format_tuning_records_table(tuning_report: TuningReport) -> pd.DataFrame:
    """Convert a TuningReport's records into a clean display DataFrame."""
    rows: list[dict[str, object]] = []
    for rec in tuning_report.records:
        rows.append(
            {
                "model": rec.display_name,
                "baseline_val": round(rec.baseline_val_score, 4),
                "baseline_adj": round(rec.baseline_adjusted_score, 4),
                "tuned_val": None
                if rec.tuned_val_score is None
                else round(rec.tuned_val_score, 4),
                "tuned_adj": (
                    None
                    if rec.tuned_adjusted_score is None
                    else round(rec.tuned_adjusted_score, 4)
                ),
                "best_cv": None
                if rec.best_cv_score is None
                else round(rec.best_cv_score, 4),
                "n_iter": rec.n_iter_run,
                "cv_folds": rec.cv_folds_used,
                "accepted": rec.accepted,
                "note": rec.note,
            }
        )
    return pd.DataFrame(rows)


def _decode_csv_bytes(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _detect_csv_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:10])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","


@st.cache_data(show_spinner=False)
def _load_uploaded_dataset(file_bytes: bytes, filename: str) -> pd.DataFrame:
    return read_table(io.BytesIO(file_bytes), filename, AutoMLConfig())


def _reset_run_state_if_file_changed(file_signature: str) -> None:
    if st.session_state.get("dataset_signature") != file_signature:
        st.session_state["dataset_signature"] = file_signature
        st.session_state.pop("run_result", None)
        st.session_state.pop("run_artifact", None)


def _render_sidebar(df: pd.DataFrame) -> dict[str, object]:
    st.sidebar.header("2. Experiment Setup")

    columns = [str(c) for c in df.columns]
    target_col = st.sidebar.selectbox(
        "Target column",
        options=columns,
        index=len(columns) - 1,
    )

    task_choice = st.sidebar.radio(
        "Problem type",
        options=("Auto-detect", "Classification", "Regression"),
        horizontal=True,
    )
    problem_override: ProblemType | None = None
    if task_choice == "Classification":
        problem_override = ProblemType.CLASSIFICATION
    elif task_choice == "Regression":
        problem_override = ProblemType.REGRESSION

    feature_candidates = [col for col in columns if col != target_col]
    extra_drop_columns = tuple(
        st.sidebar.multiselect(
            "Extra columns to drop (optional)",
            options=feature_candidates,
        )
    )

    # Preview task type to show matching candidate models in the sidebar.
    preview_task = problem_override
    if preview_task is None:
        try:
            preview_task = infer_problem(df, target_col, AutoMLConfig()).problem_type
        except EngineError:
            preview_task = None

    selected_model_keys: tuple[str, ...] | None = None
    if preview_task is not None:
        task_specs = get_models_for_task(preview_task)
        name_by_key = {spec.key: spec.display_name for spec in task_specs}
        all_keys = [spec.key for spec in task_specs]
        chosen_keys = st.sidebar.multiselect(
            "Candidate models",
            options=all_keys,
            default=all_keys,
            format_func=lambda key: name_by_key[key],
        )
        selected_model_keys = tuple(chosen_keys) if chosen_keys else None

    enable_tuning = st.sidebar.checkbox(
        "Enable hyperparameter tuning (top-K)", value=True
    )

    with st.sidebar.expander("Advanced preprocessing & tuning settings"):
        drop_duplicates = st.checkbox("Drop duplicate rows", value=True)
        drop_id_columns = st.checkbox("Auto-drop ID-like columns", value=True)
        numeric_impute = st.selectbox(
            "Numeric imputer", options=("median", "mean", "knn")
        )
        knn_neighbors = int(
            st.number_input(
                "KNN imputer neighbors", min_value=1, max_value=25, value=5, step=1
            )
        )
        categorical_impute = st.selectbox(
            "Categorical imputer", options=("most_frequent", "constant")
        )
        high_card_threshold = int(
            st.number_input(
                "High-cardinality threshold (OHE -> Frequency)",
                min_value=2,
                max_value=200,
                value=20,
                step=1,
            )
        )
        outlier_iqr_factor = float(
            st.slider(
                "Outlier IQR clipping factor",
                min_value=0.5,
                max_value=5.0,
                value=1.5,
                step=0.1,
            )
        )
        corr_threshold = float(
            st.slider(
                "Correlation pruning threshold",
                min_value=0.50,
                max_value=1.00,
                value=0.95,
                step=0.01,
            )
        )
        overfit_lambda = float(
            st.slider(
                "Overfit penalty (lambda)",
                min_value=0.0,
                max_value=2.0,
                value=0.5,
                step=0.05,
            )
        )
        cv_folds = int(
            st.slider("CV folds (tuning)", min_value=2, max_value=10, value=5, step=1)
        )
        tuning_top_k = int(
            st.slider("Tune top-K models", min_value=1, max_value=3, value=2, step=1)
        )
        tuning_n_iter = int(
            st.slider(
                "Tuning iterations per model",
                min_value=1,
                max_value=30,
                value=10,
                step=1,
            )
        )
        n_importance_repeats = int(
            st.slider(
                "Permutation importance repeats",
                min_value=1,
                max_value=15,
                value=5,
                step=1,
            )
        )
        random_seed = int(
            st.number_input("Random seed", min_value=0, max_value=999_999, value=42)
        )

    config = AutoMLConfig(
        numeric_impute_strategy=numeric_impute,
        categorical_impute_strategy=categorical_impute,
        knn_imputer_neighbors=knn_neighbors,
        high_cardinality_threshold=high_card_threshold,
        outlier_iqr_factor=outlier_iqr_factor,
        corr_filter_threshold=corr_threshold,
        overfit_lambda=overfit_lambda,
        cv_folds=cv_folds,
        tuning_top_k=tuning_top_k,
        tuning_n_iter=tuning_n_iter,
        random_seed=random_seed,
    )

    return {
        "config": config,
        "target_col": target_col,
        "problem_override": problem_override,
        "drop_duplicates": drop_duplicates,
        "drop_id_columns": drop_id_columns,
        "extra_drop_columns": extra_drop_columns,
        "selected_model_keys": selected_model_keys,
        "enable_tuning": enable_tuning,
        "n_importance_repeats": n_importance_repeats,
    }


def _render_eda_tab(
    df: pd.DataFrame,
    target_col: str,
    config: AutoMLConfig,
    problem_override: ProblemType | None,
) -> None:
    st.subheader("Dataset Preview (First 5 Rows)")
    data_report = inspect_table(df, config)

    total_cells = max(1, data_report.n_rows * data_report.n_cols)
    missing_pct = (int(df.isna().sum().sum()) / total_cells) * 100.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{data_report.n_rows:,}")
    col2.metric("Columns", f"{data_report.n_cols:,}")
    col3.metric("Duplicate Rows", f"{data_report.duplicate_rows:,}")
    col4.metric("Missing Cells", f"{missing_pct:.1f}%")

    st.dataframe(df.head(5))

    st.subheader("Column Summary")
    st.dataframe(build_column_summary(df))

    if data_report.warnings:
        with st.expander(
            f"Data quality warnings ({len(data_report.warnings)})", expanded=True
        ):
            for warning in data_report.warnings:
                st.warning(warning)

    st.subheader("Target & Task Inspection")
    inferred_type: ProblemType | None = None
    try:
        target_summary = validate_target(df, target_col, config)
        problem_info = infer_problem(df, target_col, config, override=problem_override)
        inferred_type = problem_info.problem_type

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Task Type", problem_info.problem_type.value.title())
        t2.metric(
            "Confidence",
            "Manual override"
            if problem_info.is_override
            else f"{problem_info.confidence:.0%}",
        )
        t3.metric("Valid Target Rows", f"{target_summary.n_valid:,}")
        t4.metric("Unique Target Values", f"{target_summary.n_unique:,}")

        if target_summary.leakage_warnings:
            for warning in target_summary.leakage_warnings:
                st.warning(f"Potential target leakage: {warning}")
    except EngineError as exc:
        st.error(str(exc))

    st.subheader("Exploratory Distributions")
    left, right = st.columns(2)
    with left:
        st.pyplot(plot_column_distribution(df, target_col, problem_type=inferred_type))
    with right:
        st.pyplot(plot_missing_values(data_report))

    feature_cols = [str(c) for c in df.columns if str(c) != target_col]
    if feature_cols:
        chosen_feature = st.selectbox(
            "Inspect distribution of a feature column", options=feature_cols
        )
        st.pyplot(plot_column_distribution(df, chosen_feature))

    with st.expander("Numeric Correlation Matrix"):
        st.pyplot(plot_numeric_correlation(df))


def _render_training_tab(df: pd.DataFrame, settings: dict[str, object]) -> None:
    st.subheader("Run Leak-Free AutoML Pipeline")
    st.caption(
        "Splits data 64% Train / 16% Validation / 20% Holdout Test before any imputation, "
        "scaling, encoding, feature selection, or hyperparameter tuning."
    )

    if st.button("Run AutoML", type="primary"):
        progress_bar = st.progress(0.0, text="Starting AutoML run...")

        def _on_progress(stage: str, pct: float) -> None:
            label = _STAGE_LABELS.get(stage, stage)
            progress_bar.progress(min(max(pct, 0.0), 1.0), text=label)

        try:
            result = run_automl_from_table(
                df,
                str(settings["target_col"]),
                settings["config"],  # type: ignore[arg-type]
                problem_override=settings["problem_override"],  # type: ignore[arg-type]
                drop_duplicates=bool(settings["drop_duplicates"]),
                drop_id_columns=bool(settings["drop_id_columns"]),
                extra_drop_columns=settings["extra_drop_columns"],  # type: ignore[arg-type]
                selected_model_keys=settings["selected_model_keys"],  # type: ignore[arg-type]
                enable_tuning=bool(settings["enable_tuning"]),
                n_importance_repeats=int(settings["n_importance_repeats"]),
                progress_callback=_on_progress,
            )
            st.session_state["run_result"] = result
            st.session_state["run_artifact"] = build_artifact(result)
            st.success(
                f"Completed in {result.total_runtime_seconds:.2f}s — "
                f"Winner: {result.best_model.display_name}"
            )
        except EngineError as exc:
            progress_bar.empty()
            st.error(str(exc))
            return

    run_result: AutoMLRunResult | None = st.session_state.get("run_result")
    if run_result is None:
        st.info(
            "Configure options in the sidebar and click **Run AutoML** to train models."
        )
        return

    best = run_result.best_model
    eval_report = run_result.evaluation_report
    metric_label = best.primary_metric_name.upper()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Winning Model", best.display_name)
    c2.metric(f"Validation {metric_label}", f"{best.val_score:.4f}")
    c3.metric(f"Holdout Test {metric_label}", f"{eval_report.test_score:.4f}")
    c4.metric("Overfit Gap", f"{best.overfit_gap:.4f}")

    if run_result.warnings:
        with st.expander(f"Run warnings ({len(run_result.warnings)})", expanded=True):
            for warning in run_result.warnings:
                st.warning(warning)

    st.subheader("Model Leaderboard")
    st.dataframe(build_leaderboard_table(run_result.final_leaderboard))
    st.pyplot(plot_leaderboard(run_result.final_leaderboard))

    if run_result.final_leaderboard.failures:
        with st.expander("Failed candidate models"):
            for fail in run_result.final_leaderboard.failures:
                st.error(f"{fail.display_name}: {fail.error_message}")

    with st.expander("Cleaning & Feature Selection Summary"):
        clean = run_result.cleaning_report
        fs = run_result.feature_selection_report
        st.write(
            f"**Rows:** {clean.rows_before:,} -> {clean.rows_after:,} "
            f"(dropped missing target: {clean.dropped_missing_target_rows}, "
            f"duplicates: {clean.dropped_duplicate_rows})"
        )
        if clean.dropped_columns:
            st.write(
                "**Dropped columns during cleaning:**", dict(clean.dropped_columns)
            )
        st.write(
            f"**Transformed features kept by selector:** "
            f"{fs.n_features_out} / {fs.n_features_in}"
        )
        if fs.dropped_features:
            st.write("**Pruned transformed features:**", dict(fs.dropped_features))

    if run_result.tuning_report is not None:
        with st.expander("Hyperparameter Tuning Details"):
            st.dataframe(format_tuning_records_table(run_result.tuning_report))


def _render_evaluation_tab() -> None:
    run_result: AutoMLRunResult | None = st.session_state.get("run_result")
    if run_result is None:
        st.info("Run AutoML first to view holdout test evaluation and diagnostics.")
        return

    eval_report = run_result.evaluation_report
    st.subheader(f"Holdout Evaluation — {eval_report.display_name}")

    m1, m2, m3 = st.columns(3)
    m1.metric(f"Val {eval_report.primary_metric_name}", f"{eval_report.val_score:.4f}")
    m2.metric(
        f"Test {eval_report.primary_metric_name}", f"{eval_report.test_score:.4f}"
    )
    m3.metric(
        "Generalization Gap (Val - Test)", f"{eval_report.generalization_gap:+.4f}"
    )

    metrics_df = pd.DataFrame(
        [
            {"metric": name, "test_value": round(val, 4)}
            for name, val in eval_report.test_metrics.items()
        ]
    )
    st.dataframe(metrics_df)

    st.subheader("Permutation Feature Importance (Holdout Test)")
    n_features = len(eval_report.feature_importances)
    if n_features > 1:
        top_n = st.slider(
            "Top features to display",
            min_value=1,
            max_value=min(30, n_features),
            value=min(15, n_features),
        )
    else:
        top_n = max(1, n_features)
    st.pyplot(plot_feature_importances(eval_report, top_n=top_n))

    if eval_report.problem_type == ProblemType.CLASSIFICATION:
        st.subheader("Confusion Matrix")
        normalize = st.checkbox("Normalize rows (%)", value=False)
        st.pyplot(plot_confusion_matrix(eval_report, normalize=normalize))
    else:
        st.subheader("Regression Diagnostics")
        if eval_report.residual_summary is not None:
            res = eval_report.residual_summary
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Mean Residual", f"{res.mean_residual:.4g}")
            r2.metric("Std Residual", f"{res.std_residual:.4g}")
            r3.metric("Median |Residual|", f"{res.median_abs_residual:.4g}")
            r4.metric("Max |Residual|", f"{res.max_abs_residual:.4g}")
        st.pyplot(plot_regression_diagnostics(run_result.best_model, run_result.split))


def _render_export_and_predict_tab() -> None:
    st.subheader("Export Trained Model Artifact")
    trained_artifact: ModelArtifact | None = st.session_state.get("run_artifact")

    if trained_artifact is not None:
        artifact_bytes = export_artifact_bytes(trained_artifact)
        st.write(
            f"**Model:** {trained_artifact.display_name} | "
            f"**Target:** `{trained_artifact.target_col}` | "
            f"**Test {trained_artifact.primary_metric_name}:** {trained_artifact.test_score:.4f}"
        )
        st.download_button(
            label="Download Model Bundle (.joblib)",
            data=artifact_bytes,
            file_name=f"{trained_artifact.model_key}_{trained_artifact.target_col}.joblib",
            mime="application/octet-stream",
        )
    else:
        st.info(
            "Train a model to download its .joblib bundle, or upload an existing bundle below."
        )

    st.divider()
    st.subheader("Batch Predictions on New Data")

    source_options = (
        ("Current session model", "Upload saved .joblib bundle")
        if trained_artifact is not None
        else ("Upload saved .joblib bundle",)
    )
    artifact_source = st.radio("Model source", options=source_options, horizontal=True)

    active_artifact: ModelArtifact | None = None
    if artifact_source == "Current session model":
        active_artifact = trained_artifact
    else:
        uploaded_bundle = st.file_uploader(
            "Upload .joblib model bundle", type=["joblib"]
        )
        if uploaded_bundle is not None:
            try:
                active_artifact = load_artifact_bytes(uploaded_bundle.getvalue())
                st.success(
                    f"Loaded {active_artifact.display_name} "
                    f"(expects {len(active_artifact.expected_features)} feature column(s))."
                )
            except EngineError as exc:
                st.error(str(exc))

    if active_artifact is None:
        return

    with st.expander("Expected input feature columns"):
        st.write(list(active_artifact.expected_features))

    pred_file = st.file_uploader(
        "Upload new data for prediction (.csv or .xlsx)",
        type=["csv", "xlsx"],
        key="prediction_file_uploader",
    )
    if pred_file is None:
        return

    try:
        new_df = read_prediction_table(pred_file.getvalue(), pred_file.name)
        pred_result = predict_with_artifact(active_artifact, new_df)
    except EngineError as exc:
        st.error(str(exc))
        return

    for warning in pred_result.warnings:
        st.warning(warning)

    output_df = pd.concat([new_df, pred_result.to_dataframe()], axis=1)
    st.write(f"Generated **{len(output_df):,}** predictions (showing first 20 rows):")
    st.dataframe(output_df.head(20))

    csv_output = output_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Predictions (.csv)",
        data=csv_output,
        file_name=f"predictions_{Path(pred_file.name).stem}.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(page_title="AutoML Engine", layout="wide")
    st.title("Leak-Free AutoML Studio")
    st.caption(
        "Upload tabular data to preview rows and distributions, train and tune models "
        "without data leakage, inspect holdout diagnostics, and export deployable artifacts."
    )

    st.sidebar.header("1. Upload Dataset")
    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV or Excel file", type=["csv", "xlsx"]
    )

    if uploaded_file is None:
        st.info(
            "Upload a `.csv` or `.xlsx` file from the sidebar to inspect the first 5 rows, "
            "explore distributions, and start training."
        )
        _render_export_and_predict_tab()
        return

    file_bytes = uploaded_file.getvalue()
    file_signature = f"{uploaded_file.name}:{hashlib.sha256(file_bytes).hexdigest()}"
    _reset_run_state_if_file_changed(file_signature)

    try:
        df = _load_uploaded_dataset(file_bytes, uploaded_file.name)
    except EngineError as exc:
        st.error(str(exc))
        return

    settings = _render_sidebar(df)

    tab_eda, tab_train, tab_eval, tab_predict = st.tabs(
        [
            "1. Data & EDA",
            "2. Train & Leaderboard",
            "3. Evaluation & Diagnostics",
            "4. Export & Predict",
        ]
    )

    with tab_eda:
        _render_eda_tab(
            df,
            str(settings["target_col"]),
            settings["config"],  # type: ignore[arg-type]
            settings["problem_override"],  # type: ignore[arg-type]
        )

    with tab_train:
        _render_training_tab(df, settings)

    with tab_eval:
        _render_evaluation_tab()

    with tab_predict:
        _render_export_and_predict_tab()


if __name__ == "__main__":
    main()
