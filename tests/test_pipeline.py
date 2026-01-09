import pandas as pd

from src.student_performance.data import add_targets
from src.student_performance.features import train_test_preprocess
from src.student_performance.models import (
    train_logistic,
    train_tree,
    evaluate_classifier,
)

def _sample_df(n=60):
    """Small synthetic dataset to test the whole pipeline."""
    df = pd.DataFrame({
        "gender": ["female", "male"] * (n // 2) + (["female"] if n % 2 else []),
        "race/ethnicity": ["group A", "group B"] * (n // 2) + (["group A"] if n % 2 else []),
        "parental level of education": [
            "high school",
            "bachelor's degree",
        ] * (n // 2) + (["high school"] if n % 2 else []),
        "lunch": ["standard", "free/reduced"] * (n // 2) + (["standard"] if n % 2 else []),
        "test preparation course": ["none", "completed"] * (n // 2) + (["none"] if n % 2 else []),
        "math score": [70, 40] * (n // 2) + ([70] if n % 2 else []),
        "reading score": [72, 42] * (n // 2) + ([72] if n % 2 else []),
        "writing score": [68, 38] * (n // 2) + ([68] if n % 2 else []),
    })
    return add_targets(df, pass_threshold=60.0)

def test_end_to_end_training_and_metrics():
    # 1) Build a small fake dataset
    df = _sample_df(60)

    # 2) Preprocess + split
    prepared = train_test_preprocess(
        df,
        target="pass_fail",
        test_size=0.2,
        random_state=42,
        stratify=True,
    )

    # 3) Train models
    logit = train_logistic(prepared.X_train, prepared.y_train)
    tree = train_tree(prepared.X_train, prepared.y_train, max_depth=3)

    # 4) Evaluate
    m1 = evaluate_classifier(logit, prepared.X_test, prepared.y_test, "logit")
    m2 = evaluate_classifier(tree, prepared.X_test, prepared.y_test, "tree")

    # 5) Basic checks on the returned metric dicts
    for m in (m1, m2):
        for key in ("model", "accuracy", "precision", "recall", "f1", "roc_auc", "tn", "fp", "fn", "tp"):
            assert key in m
