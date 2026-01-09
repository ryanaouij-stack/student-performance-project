from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_data(csv_path: str) -> pd.DataFrame:
    """
    Load the student performance CSV into a DataFrame.

    Uses sep=None (Python engine) so pandas can sniff the delimiter.
    Also cleans column names (BOM/quotes/spaces).
    """
    p = Path(csv_path)

    df = pd.read_csv(p, sep=None, engine="python", encoding="utf-8-sig")

    # If still 1 column, force comma as a last resort
    if df.shape[1] == 1:
        df = pd.read_csv(p, sep=",", engine="python", encoding="utf-8-sig")

    # Clean column names
    df.columns = [str(c).replace("\ufeff", "").strip().strip('"') for c in df.columns]

    return df


def add_targets(df: pd.DataFrame, pass_threshold: float = 60.0) -> pd.DataFrame:
    """
    Add two target columns:
      - final_grade: average of math/reading/writing
      - pass_fail: 1 if final_grade >= pass_threshold else 0
    """
    df = df.copy()

    # Find the 3 score columns robustly
    wanted = ["math score", "reading score", "writing score"]
    lut = {str(c).lower().strip(): c for c in df.columns}

    score_cols = []
    for w in wanted:
        if w not in lut:
            raise ValueError(f"Missing column '{w}'. Found columns: {list(df.columns)}")
        score_cols.append(lut[w])

    # Ensure numeric
    for c in score_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=score_cols)

    df["final_grade"] = df[score_cols].mean(axis=1)
    df["pass_fail"] = (df["final_grade"] >= pass_threshold).astype(int)

    return df





