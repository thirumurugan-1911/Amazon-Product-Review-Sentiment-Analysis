"""
Model Training Module
Trains and compares classification models for Amazon Product Review Sentiment Analysis.

Models:
1. Logistic Regression
2. Multinomial Naive Bayes

A Scikit-learn Pipeline (TF-IDF vectorizer + classifier) is used to prevent
data leakage: the vectorizer is fitted only on the training data.
"""

import os
import pandas as pd
import numpy as np
import joblib
import warnings
from typing import Tuple, Dict, Any, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, precision_score, recall_score
)

warnings.filterwarnings('ignore')


def create_pipeline(model_name: str = 'logistic_regression') -> Pipeline:
    """
    Create a machine learning pipeline with TF-IDF vectorizer and classifier.

    Parameters:
    model_name (str): Name of the model ('logistic_regression' or 'naive_bayes')

    Returns:
    Pipeline: Scikit-learn pipeline with vectorizer and classifier
    """
    if model_name == 'logistic_regression':
        classifier = LogisticRegression(
            random_state=42,
            max_iter=1000,
            solver='lbfgs'
        )
    elif model_name == 'naive_bayes':
        classifier = MultinomialNB(alpha=1.0)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words='english',
            lowercase=True,
            sublinear_tf=True
        )),
        ('classifier', classifier)
    ])

    return pipeline


def load_trained_model(model_path: str) -> Optional[Pipeline]:
    """
    Load a trained model pipeline from disk.

    Parameters:
    model_path (str): Path to the saved model file

    Returns:
    Optional[Pipeline]: Loaded pipeline or None if error
    """
    try:
        if not os.path.exists(model_path):
            print(f"[INFO] Model file not found: {model_path}")
            return None

        pipeline = joblib.load(model_path)
        print(f"[INFO] Model loaded from: {model_path}")
        return pipeline
    except Exception as e:
        print(f"[ERROR] Error loading model: {e}")
        return None


def train_models(
    X: pd.Series,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[Dict[str, Pipeline], Dict[str, float], Dict[str, Any]]:
    """
    Train multiple classification models and evaluate them.

    Parameters:
    X (pd.Series): Review text data
    y (pd.Series): Numeric sentiment labels
    test_size (float): Fraction of data for testing
    random_state (int): Random seed for reproducibility

    Returns:
    Tuple of:
    - Dict of trained pipelines
    - Dict of F1 scores on test set
    - Dict of evaluation results (metrics, predictions, confusion matrix, y_test)
    """
    # Work on copies so the original data is not mutated
    y = y.copy()

    # Handle datasets with more than 2 classes (e.g. positive/negative/neutral).
    # For this binary sentiment app, merge neutral (2) into negative (0) when
    # the neutral class is too small for a stratified split.
    unique_classes = np.unique(y)
    if len(unique_classes) > 2:
        class_counts = {int(c): int((y == c).sum()) for c in unique_classes}
        print(f"[INFO] Class distribution: {class_counts}")

        if 2 in class_counts and class_counts[2] < 3:
            print("[INFO] Merging neutral class with negative class for binary classification")
            y[y == 2] = 0  # Map neutral to negative

    # Make sure labels are integers
    y = y.astype(int)

    # Split data with stratified split to keep class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"[INFO] Training: {len(X_train)} reviews, Testing: {len(X_test)} reviews")
    print(f"[INFO] Class distribution - Train: {np.bincount(y_train).tolist()}, "
          f"Test: {np.bincount(y_test).tolist()}")

    # Models to train
    model_names = ['logistic_regression', 'naive_bayes']

    trained_models = {}
    f1_scores = {}
    evaluation_results = {}

    for model_name in model_names:
        print(f"\n[INFO] Training {model_name.replace('_', ' ').title()}...")

        # Create and train pipeline
        pipeline = create_pipeline(model_name)
        pipeline.fit(X_train, y_train)

        # Make predictions
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test) if hasattr(pipeline, 'predict_proba') else None

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        # Store results
        trained_models[model_name] = pipeline
        f1_scores[model_name] = f1

        evaluation_results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': y_pred,
            'probabilities': y_prob,
            'y_test': y_test,
            'classification_report': classification_report(
                y_test, y_pred, output_dict=True, zero_division=0
            ),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }

        print(f"   [METRIC] Accuracy:  {accuracy:.4f}")
        print(f"   [METRIC] Precision: {precision:.4f}")
        print(f"   [METRIC] Recall:    {recall:.4f}")
        print(f"   [METRIC] F1-Score:  {f1:.4f}")

    # Select best model based on F1-score
    best_model_name = max(f1_scores, key=f1_scores.get)
    print(f"\n[BEST] Best model: {best_model_name.replace('_', ' ').title()} "
          f"(F1-score: {f1_scores[best_model_name]:.4f})")

    return trained_models, f1_scores, evaluation_results


def evaluate_single_model(pipeline: Pipeline, X_test: pd.Series, y_test: pd.Series) -> Dict[str, Any]:
    """
    Evaluate a single trained model.

    Parameters:
    pipeline: Trained scikit-learn pipeline
    X_test: Test feature data
    y_test: Test labels

    Returns:
    Dict containing evaluation metrics
    """
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test) if hasattr(pipeline, 'predict_proba') else None

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'predictions': y_pred,
        'probabilities': y_prob,
        'classification_report': report,
        'confusion_matrix': cm
    }


def save_model(pipeline: Pipeline, model_path: str) -> bool:
    """
    Save a trained pipeline to disk using Joblib.

    Parameters:
    pipeline: Trained scikit-learn pipeline
    model_path (str): Output file path

    Returns:
    bool: True if saved successfully
    """
    try:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(pipeline, model_path)
        print(f"[SAVE] Model saved to: {model_path}")
        return True
    except Exception as e:
        print(f"[ERROR] Error saving model: {e}")
        return False


def get_feature_importance(pipeline: Pipeline, top_n: int = 20) -> list:
    """
    Get important features (words) from the trained model.

    Parameters:
    pipeline: Trained pipeline with TfidfVectorizer
    top_n (int): Number of top features to return

    Returns:
    list: List of (word, importance) tuples
    """
    try:
        tfidf = pipeline.named_steps['tfidf']
        classifier = pipeline.named_steps['classifier']

        feature_names = tfidf.get_feature_names_out()

        # Get coefficients/importance depending on classifier type
        if hasattr(classifier, 'coef_'):
            # Logistic Regression
            coefficients = classifier.coef_[0]
        elif hasattr(classifier, 'feature_log_prob_'):
            # Naive Bayes - use log probability difference
            coefficients = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
        else:
            return []

        # Create word-importance pairs
        word_importance = list(zip(feature_names, coefficients))

        # Sort by absolute importance
        word_importance.sort(key=lambda x: abs(x[1]), reverse=True)

        return word_importance[:top_n]

    except Exception as e:
        print(f"[WARN] Could not extract feature importance: {e}")
        return []
