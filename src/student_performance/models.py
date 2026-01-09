from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    mean_squared_error,
    r2_score,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


def train_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    C: float = 1.0,
    max_iter: int = 2000,
) -> LogisticRegression:
    """
    Train a Logistic Regression classifier.
    
    Args:
        X_train: Training features
        y_train: Training labels
        C: Inverse of regularization strength
        max_iter: Maximum number of iterations
        
    Returns:
        Trained LogisticRegression model
    """
    model = LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver="liblinear",  # good for binary & small/medium datasets
    )
    model.fit(X_train, y_train)
    return model


def train_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_depth: int = 3,
    random_state: int = 42,
) -> DecisionTreeClassifier:
    """
    Train a shallow Decision Tree classifier.
    
    Args:
        X_train: Training features
        y_train: Training labels
        max_depth: Maximum depth of the tree
        random_state: Random seed for reproducibility
        
    Returns:
        Trained DecisionTreeClassifier model
    """
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 300,
    random_state: int = 42,
) -> RandomForestClassifier:
    """
    Train a Random Forest classifier.
    
    Args:
        X_train: Training features
        y_train: Training labels
        n_estimators: Number of trees in the forest
        random_state: Random seed for reproducibility
        
    Returns:
        Trained RandomForestClassifier model
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_classifier(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
) -> Dict[str, float]:
    """
    Evaluate a classifier and return comprehensive metrics.
    
    Args:
        model: Trained classifier (must have predict method)
        X_test: Test features
        y_test: True test labels
        model_name: Name identifier for the model
        
    Returns:
        Dictionary containing accuracy, precision, recall, f1, roc_auc,
        and confusion matrix values (tn, fp, fn, tp)
    """
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # ROC-AUC if available
    roc_auc: Optional[float] = None
    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, proba)
    except Exception:
        roc_auc = None

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    out = {
        "model": model_name,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(roc_auc) if roc_auc is not None else np.nan,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }
    return out


def coefficients_table(
    model: LogisticRegression,
    feature_names: List[str],
    top_n: int = 15,
) -> pd.DataFrame:
    """
    Extract and rank top coefficients from a Logistic Regression model.
    
    Args:
        model: Trained LogisticRegression model
        feature_names: List of feature names (after preprocessing)
        top_n: Number of top features to return
        
    Returns:
        DataFrame with features and their coefficients, sorted by absolute value
    """
    if not hasattr(model, "coef_"):
        raise ValueError("Model has no coef_ attribute (not a linear model).")

    coefs = model.coef_.ravel()
    df = pd.DataFrame({"feature": feature_names, "coef": coefs})
    df["abs_coef"] = df["coef"].abs()
    df = df.sort_values("abs_coef", ascending=False).head(top_n).drop(columns=["abs_coef"])
    return df


def feature_importances_table(
    model: DecisionTreeClassifier,
    feature_names: List[str],
    top_n: int = 15,
) -> pd.DataFrame:
    """
    Extract and rank top feature importances from a tree-based model.
    
    Args:
        model: Trained tree-based model (DecisionTree or RandomForest)
        feature_names: List of feature names (after preprocessing)
        top_n: Number of top features to return
        
    Returns:
        DataFrame with features and their importances, sorted descending
    """
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model has no feature_importances_ attribute.")

    imps = model.feature_importances_
    df = pd.DataFrame({"feature": feature_names, "importance": imps})
    df = df.sort_values("importance", ascending=False).head(top_n)
    return df


def train_linear_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> LinearRegression:
    """
    Train a simple Linear Regression model to predict final_grade.
    
    Args:
        X_train: Training features
        y_train: Training target (continuous)
        
    Returns:
        Trained LinearRegression model
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_random_forest_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> RandomForestRegressor:
    """
    Train a Random Forest regressor to predict final_grade.
    
    Args:
        X_train: Training features
        y_train: Training target (continuous)
        random_state: Random seed for reproducibility
        
    Returns:
        Trained RandomForestRegressor model
    """
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_regressor(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
) -> dict:
    """
    Evaluate a regression model using MSE, RMSE and R2.
    
    Args:
        model: Trained regressor (must have predict method)
        X_test: Test features
        y_test: True test values
        model_name: Name identifier for the model
        
    Returns:
        Dictionary containing MSE, RMSE, and R2 score
    """
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)

    return {
        "model": model_name,
        "MSE": float(mse),
        "RMSE": rmse,
        "R2": float(r2),
    }