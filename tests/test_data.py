import pandas as pd
from src.student_performance.data import add_targets

def test_add_targets_creates_columns_and_values():
    # Small dummy dataframe with the same columns as the real data
    df = pd.DataFrame({
        "gender": ["female", "male"],
        "race/ethnicity": ["group A", "group B"],
        "parental level of education": ["high school", "bachelor's degree"],
        "lunch": ["standard", "free/reduced"],
        "test preparation course": ["none", "completed"],
        "math score": [60, 40],
        "reading score": [60, 40],
        "writing score": [60, 40],
    })

    out = add_targets(df, pass_threshold=60.0)

    # Columns created
    assert "final_grade" in out.columns
    assert "pass_fail" in out.columns

    # First student should pass, second should fail
    assert out.loc[0, "final_grade"] == 60.0
    assert out.loc[0, "pass_fail"] == 1
    assert out.loc[1, "final_grade"] == 40.0
    assert out.loc[1, "pass_fail"] == 0
