from pathlib import Path

import pandas as pd

from src.student_performance.data import load_data, add_targets
from src.student_performance.viz import (
    make_all_figures,
    save_confusion_matrix,
    save_roc_curve_comparison,
    save_regression_pred_vs_actual,
    save_regression_residuals_hist,
)
from src.student_performance.features import train_test_preprocess
from src.student_performance.models import (
    train_logistic,
    train_tree,
    train_random_forest,
    evaluate_classifier,
    coefficients_table,
    feature_importances_table,
    train_linear_regression,
    train_random_forest_regressor,
    evaluate_regressor,
)


def main() -> None:
    # --- Load data
    csv_path = Path(__file__).parent / "data" / "StudentsPerformance_clean.csv"
    df = load_data(str(csv_path))
    df = add_targets(df, pass_threshold=60.0)

    # --- Output dirs
    fig_dir = Path(__file__).parent / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics_dir = Path(__file__).parent / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # --- Figures (EDA)
    make_all_figures(df, fig_dir)
    print(f"[INFO] Figures saved to: {fig_dir}")

    # ------------------------------------------------------------------
    # Classification Task A: Pre-exam prediction (NO SCORES) - Early warning
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("CLASSIFICATION TASK A: Pre-exam Prediction (Early Warning / NO SCORES)")
    print("=" * 70)

    prepared_pre = train_test_preprocess(
        df=df,
        target="pass_fail",
        test_size=0.2,
        random_state=42,
        stratify=True,
        drop_feature_cols=("math score", "reading score", "writing score", "final_grade"),
    )

    print("[INFO] Prepared data (Pre-exam)")
    print("Train shape:", prepared_pre.X_train.shape, " Test shape:", prepared_pre.X_test.shape)
    print("Categorical cols:", prepared_pre.categorical_cols)
    print("Numeric cols:", prepared_pre.numeric_cols)

    # --- Models (Pre-exam)
    logit_pre = train_logistic(prepared_pre.X_train, prepared_pre.y_train)
    tree_pre = train_tree(prepared_pre.X_train, prepared_pre.y_train, max_depth=3)
    rf_pre = train_random_forest(prepared_pre.X_train, prepared_pre.y_train, random_state=42)

    # --- Evaluation (Pre-exam)
    m1_pre = evaluate_classifier(logit_pre, prepared_pre.X_test, prepared_pre.y_test, "logistic_regression_pre")
    m2_pre = evaluate_classifier(tree_pre, prepared_pre.X_test, prepared_pre.y_test, "decision_tree_depth3_pre")
    m3_pre = evaluate_classifier(rf_pre, prepared_pre.X_test, prepared_pre.y_test, "random_forest_pre")

    metrics_pre_df = pd.DataFrame([m1_pre, m2_pre, m3_pre])
    print("\n=== Metrics (Pre-exam / test set) ===")
    print(metrics_pre_df.to_string(index=False))

    # --- Save metrics
    metrics_pre_path = metrics_dir / "metrics_classification_pre_exam.csv"
    metrics_pre_df.to_csv(metrics_pre_path, index=False)
    print(f"\n[SAVED] {metrics_pre_path}")

    # --- Figures
    save_confusion_matrix(
        rf_pre,
        prepared_pre.X_test,
        prepared_pre.y_test,
        fig_dir / "confusion_matrix_pre_exam_random_forest.png",
        title="Confusion Matrix (Pre-exam / Random Forest)",
    )

    save_roc_curve_comparison(
        {
            "logistic_regression": logit_pre,
            "decision_tree_depth3": tree_pre,
            "random_forest": rf_pre,
        },
        prepared_pre.X_test,
        prepared_pre.y_test,
        fig_dir / "roc_curve_pre_exam.png",
    )

    # --- Interpretability (Pre-exam)
    print("\n=== Top coefficients (Logistic Regression - Pre-exam) ===")
    coef_pre_df = coefficients_table(logit_pre, prepared_pre.feature_names, top_n=15)
    print(coef_pre_df.to_string(index=False))
    coef_pre_df.to_csv(metrics_dir / "logreg_coefficients_pre_exam.csv", index=False)

    print("\n=== Top importances (Decision Tree - Pre-exam) ===")
    imp_pre_df = feature_importances_table(tree_pre, prepared_pre.feature_names, top_n=15)
    print(imp_pre_df.to_string(index=False))
    imp_pre_df.to_csv(metrics_dir / "tree_importances_pre_exam.csv", index=False)

    print(f"\n[DONE] Classification (Pre-exam). Metrics: {metrics_pre_path} | Figures: {fig_dir}")

    # ------------------------------------------------------------------
    # Classification Task B: Post-exam prediction (WITH SCORES) - Upper bound
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("CLASSIFICATION TASK B: Post-exam Prediction (WITH SCORES / Upper Bound)")
    print("=" * 70)

    prepared_post = train_test_preprocess(
        df=df,
        target="pass_fail",
        test_size=0.2,
        random_state=42,
        stratify=True,
        # no drop_feature_cols -> scores included
    )

    print("[INFO] Prepared data (Post-exam)")
    print("Train shape:", prepared_post.X_train.shape, " Test shape:", prepared_post.X_test.shape)
    print("Categorical cols:", prepared_post.categorical_cols)
    print("Numeric cols:", prepared_post.numeric_cols)

    # --- Models (Post-exam)
    logit_post = train_logistic(prepared_post.X_train, prepared_post.y_train)
    tree_post = train_tree(prepared_post.X_train, prepared_post.y_train, max_depth=3)
    rf_post = train_random_forest(prepared_post.X_train, prepared_post.y_train, random_state=42)

    # --- Evaluation (Post-exam)
    m1_post = evaluate_classifier(logit_post, prepared_post.X_test, prepared_post.y_test, "logistic_regression_post")
    m2_post = evaluate_classifier(tree_post, prepared_post.X_test, prepared_post.y_test, "decision_tree_depth3_post")
    m3_post = evaluate_classifier(rf_post, prepared_post.X_test, prepared_post.y_test, "random_forest_post")

    metrics_post_df = pd.DataFrame([m1_post, m2_post, m3_post])
    print("\n=== Metrics (Post-exam / test set) ===")
    print(metrics_post_df.to_string(index=False))

    # --- Save metrics
    metrics_post_path = metrics_dir / "metrics_classification_post_exam.csv"
    metrics_post_df.to_csv(metrics_post_path, index=False)
    print(f"\n[SAVED] {metrics_post_path}")

    # --- Figures
    save_confusion_matrix(
        rf_post,
        prepared_post.X_test,
        prepared_post.y_test,
        fig_dir / "confusion_matrix_post_exam_random_forest.png",
        title="Confusion Matrix (Post-exam / Random Forest)",
    )

    save_roc_curve_comparison(
        {
            "logistic_regression": logit_post,
            "decision_tree_depth3": tree_post,
            "random_forest": rf_post,
        },
        prepared_post.X_test,
        prepared_post.y_test,
        fig_dir / "roc_curve_post_exam.png",
    )

    # --- Interpretability (Post-exam)
    print("\n=== Top coefficients (Logistic Regression - Post-exam) ===")
    coef_post_df = coefficients_table(logit_post, prepared_post.feature_names, top_n=15)
    print(coef_post_df.to_string(index=False))
    coef_post_df.to_csv(metrics_dir / "logreg_coefficients_post_exam.csv", index=False)

    print("\n=== Top importances (Decision Tree - Post-exam) ===")
    imp_post_df = feature_importances_table(tree_post, prepared_post.feature_names, top_n=15)
    print(imp_post_df.to_string(index=False))
    imp_post_df.to_csv(metrics_dir / "tree_importances_post_exam.csv", index=False)

    print(f"\n[DONE] Classification (Post-exam). Metrics: {metrics_post_path} | Figures: {fig_dir}")

    # ------------------------------------------------------------------
    # Regression: predict final_grade (CAT-ONLY)
    # ------------------------------------------------------------------
    print("\n=== Regression: predict final_grade (CAT-ONLY) ===")

    prepared_reg = train_test_preprocess(
        df=df,
        target="final_grade",
        test_size=0.2,
        random_state=42,
        stratify=False,  # continuous target
        drop_feature_cols=("math score", "reading score", "writing score"),
    )

    # --- Guard / proof (no leakage): show which columns are used
    print("\n[Regression sanity check]")
    print("Categorical cols (regression):", prepared_reg.categorical_cols)
    print("Numeric cols (regression):", prepared_reg.numeric_cols)

    forbidden_scores = {"math score", "reading score", "writing score"}
    if any(c in forbidden_scores for c in prepared_reg.numeric_cols):
        raise RuntimeError("Leakage detected: score columns are present in regression features.")

    if "pass_fail" in prepared_reg.numeric_cols or "pass_fail" in prepared_reg.categorical_cols:
        raise RuntimeError("Leakage detected: pass_fail is present in regression features.")

    # --- Train regression models
    lin_reg = train_linear_regression(prepared_reg.X_train, prepared_reg.y_train)
    rf_reg = train_random_forest_regressor(prepared_reg.X_train, prepared_reg.y_train, random_state=42)

    # --- Evaluate on the test set (regression)
    regression_results: list[dict] = [
        evaluate_regressor(lin_reg, prepared_reg.X_test, prepared_reg.y_test, "linear_regression"),
        evaluate_regressor(rf_reg, prepared_reg.X_test, prepared_reg.y_test, "random_forest_regressor"),
    ]

    regression_metrics_df = pd.DataFrame(regression_results)
    print("\n=== Regression metrics (test set) ===")
    print(regression_metrics_df.to_string(index=False))

    regression_metrics_path = metrics_dir / "metrics_regression.csv"
    regression_metrics_df.to_csv(regression_metrics_path, index=False)
    print(f"\n[SAVED] {regression_metrics_path}")

    # --- Regression figures (Linear Regression only, high ROI)
    y_pred_lin = lin_reg.predict(prepared_reg.X_test)

    save_regression_pred_vs_actual(
        prepared_reg.y_test,
        y_pred_lin,
        fig_dir / "reg_pred_vs_actual_linear.png",
        title="Predicted vs Actual (Linear Regression)",
    )

    res_lin = prepared_reg.y_test - y_pred_lin
    save_regression_residuals_hist(
        res_lin,
        fig_dir / "reg_residuals_linear.png",
        title="Residuals (Linear Regression)",
    )

    print(f"\n[DONE] Regression. Metrics: {regression_metrics_path} | Figures: {fig_dir}")


if __name__ == "__main__":
    main()
