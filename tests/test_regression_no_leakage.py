from pathlib import Path

from src.student_performance.data import load_data, add_targets
from src.student_performance.features import train_test_preprocess


def test_regression_no_scores_in_features():
    data_path = Path("data") / "StudentsPerformance_clean.csv"
    df = load_data(str(data_path))
    df = add_targets(df)

    prepared_reg = train_test_preprocess(
        df=df,
        target="final_grade",
        stratify=False,
        drop_feature_cols=("math score", "reading score", "writing score"),
    )

    # Raw feature lists (before transform)
    assert "math score" not in prepared_reg.numeric_cols
    assert "reading score" not in prepared_reg.numeric_cols
    assert "writing score" not in prepared_reg.numeric_cols

    assert "pass_fail" not in prepared_reg.numeric_cols
    assert "pass_fail" not in prepared_reg.categorical_cols

    assert "final_grade" not in prepared_reg.numeric_cols
    assert "final_grade" not in prepared_reg.categorical_cols

    # Transformed feature names (after ColumnTransformer)
    forbidden_prefixes = (
        "num__math score",
        "num__reading score",
        "num__writing score",
        "num__pass_fail",
        "num__final_grade",
    )
    assert not any(name.startswith(forbidden_prefixes) for name in prepared_reg.feature_names)
