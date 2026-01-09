from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _make_onehot() -> OneHotEncoder:
    """
    Robust OneHotEncoder across sklearn versions:
    - new: sparse_output
    - old: sparse
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


@dataclass
class PreparedData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    feature_names: List[str]
    categorical_cols: List[str]
    numeric_cols: List[str]


def prepare_xy(
    df: pd.DataFrame,
    target: str = "pass_fail",
    drop_cols: Tuple[str, ...] = ("final_grade", "pass_fail"),
    drop_feature_cols: Tuple[str, ...] = (),
) -> Tuple[pd.DataFrame, pd.Series]:
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found in df.columns: {list(df.columns)}")

    # Always drop the target from X
    to_drop = set(drop_cols) | set(drop_feature_cols) | {target}

    X = df.drop(columns=[c for c in to_drop if c in df.columns]).copy()
    y = df[target].copy()
    return X, y


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()

    transformers = []
    if len(numeric_cols) > 0:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if len(categorical_cols) > 0:
        transformers.append(("cat", _make_onehot(), categorical_cols))

    if len(transformers) == 0:
        raise ValueError("No usable columns found (no numeric, no categorical).")

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, categorical_cols, numeric_cols


def train_test_preprocess(
    df: pd.DataFrame,
    target: str = "pass_fail",
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
    drop_feature_cols: Tuple[str, ...] = (),
) -> PreparedData:
    X, y = prepare_xy(df, target=target, drop_feature_cols=drop_feature_cols)
    ...

    strat = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )

    preprocessor, cat_cols, num_cols = build_preprocessor(X_train)

    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    # Feature names after preprocessing
    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except Exception:
        # fallback (rare)
        feature_names = [f"f{i}" for i in range(X_train_t.shape[1])]

    return PreparedData(
        X_train=np.asarray(X_train_t),
        X_test=np.asarray(X_test_t),
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
        preprocessor=preprocessor,
        feature_names=feature_names,
        categorical_cols=cat_cols,
        numeric_cols=num_cols,
    )
