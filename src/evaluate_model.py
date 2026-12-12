"""
Model Evaluation Module
Evaluates trained classification models and generates visualization-ready metrics.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
from typing import Dict, Any, Optional

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

warnings.filterwarnings('ignore')

# Set seaborn style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 8)


def plot_confusion_matrix(cm: np.ndarray, classes: list = None,
                          title: str = 'Confusion Matrix',
                          save_path: str = None) -> None:
    """
    Plot a confusion matrix heatmap.

    Parameters:
    cm (np.ndarray): Confusion matrix
    classes (list): Class labels
    title (str): Plot title
    save_path (str): Path to save the figure (optional)
    """
    if classes is None:
        classes = ['Negative', 'Positive']

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")

    plt.show()


def plot_model_comparison(f1_scores: Dict[str, float],
                          accuracies: Dict[str, float] = None,
                          save_path: str = None) -> None:
    """
    Plot a comparison bar chart of model F1-scores and accuracies.

    Parameters:
    f1_scores (Dict[str, float]): Dictionary of model names to F1-scores
    accuracies (Dict[str, float]): Dictionary of model names to accuracies (optional)
    save_path (str): Path to save the figure (optional)
    """
    models = list(f1_scores.keys())
    f1_values = list(f1_scores.values())

    if accuracies:
        acc_values = list(accuracies.values())
    else:
        acc_values = None

    fig, ax = plt.subplots(figsize=(10, 6))

    x_pos = np.arange(len(models))
    width = 0.35

    # Plot F1 scores
    bars1 = ax.bar(x_pos - width / 2, f1_values, width, label='F1-Score', color='#3498db')

    # Plot accuracies if provided
    if accuracies and acc_values is not None:
        bars2 = ax.bar(x_pos + width / 2, acc_values, width, label='Accuracy', color='#e74c3c')

    ax.set_xticks(x_pos)
    ax.set_xticklabels([m.replace('_', '\n') for m in models], fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison: F1-Score and Accuracy', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.set_ylim(0, 1.1)

    # Add value labels on top of bars
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

    if accuracies and acc_values is not None:
        for bar in bars2:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison chart saved to: {save_path}")

    plt.show()


def plot_metric_comparison(metrics_data: Dict[str, Dict[str, float]],
                           metric_name: str, save_path: str = None) -> None:
    """
    Plot comparison of a specific metric across models.

    Parameters:
    metrics_data (Dict[str, Dict[str, float]]): Model evaluation data
    metric_name (str): Name of the metric to compare (e.g., 'f1_score', 'accuracy')
    save_path (str): Path to save the figure (optional)
    """
    models = list(metrics_data.keys())
    values = [metrics_data[m][metric_name] for m in models]

    plt.figure(figsize=(10, 6))
    colors = ['#e74c3c', '#2ecc71'] if len(models) >= 2 else ['#3498db']

    bars = plt.bar(models, values, color=colors[:len(models)])
    plt.title(f'{metric_name.replace("_").title()} Comparison Across Models',
              fontsize=14, fontweight='bold')
    plt.ylabel(metric_name.replace('_', ' ').title(), fontsize=12)
    plt.ylim(0, 1.1)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.annotate(f'{height:.3f}',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points",
                     ha='center', va='bottom', fontsize=11)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"{metric_name} chart saved to: {save_path}")

    plt.show()


def generate_classification_report_text(y_test: pd.Series,
                                         y_pred: np.ndarray,
                                         target_names: list = None) -> str:
    """
    Generate a human-readable classification report.

    Parameters:
    y_test: True labels
    y_pred: Predicted labels
    target_names: Names of target classes

    Returns:
    str: Formatted classification report
    """
    if target_names is None:
        target_names = ['Negative', 'Positive']

    report = classification_report(y_test, y_pred, target_names=target_names,
                                   zero_division=0)
    return report


def evaluate_and_visualize(pipeline: Any, X_test: pd.Series, y_test: pd.Series,
                           model_name: str = 'Model', save_outputs: bool = True) -> Dict[str, Any]:
    """
    Comprehensive evaluation with visualizations.

    Parameters:
    pipeline: Trained scikit-learn pipeline
    X_test: Test feature data
    y_test: Test labels
    model_name (str): Name of the model for labeling
    save_outputs (bool): Whether to save visualization files

    Returns:
    Dict: All evaluation metrics and results
    """
    # Get evaluation results
    results = evaluate_single_model(pipeline, X_test, y_test)

    # Convert numeric labels to names for display
    label_map = {0: 'Negative', 1: 'Positive'}
    if y_test.dtype in [np.int64, np.int32]:
        y_test_names = y_test.map(label_map)
        y_pred_names = pd.Series(y_pred).map(label_map).values
    else:
        y_test_names = y_test
        y_pred_names = y_pred

    # Plot confusion matrix
    cm = results['confusion_matrix']
    if save_outputs:
        plot_confusion_matrix(cm, classes=['Negative', 'Positive'],
                              title=f'{model_name} - Confusion Matrix',
                              save_path=f'outputs/confusion_matrix_{model_name.lower().replace(" ", "_")}.png')

    # Print classification report
    print(f"\n{model_name} Classification Report:")
    print("=" * 60)
    print(results['classification_report'])
    print("=" * 60)

    # Display metrics summary
    print(f"\n{model_name} Evaluation Metrics:")
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1-Score:  {results['f1_score']:.4f}")

    return results


def create_metrics_dataframe(evaluation_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    Create a DataFrame summarizing evaluation results for all models.

    Parameters:
    evaluation_results: Dict of model evaluation results

    Returns:
    pd.DataFrame: Summary table with metrics for each model
    """
    rows = []
    for model_name, results in evaluation_results.items():
        rows.append({
            'Model': model_name.replace('_', ' ').title(),
            'Accuracy': results['accuracy'],
            'Precision': results['precision'],
            'Recall': results['recall'],
            'F1-Score': results['f1_score']
        })

    df = pd.DataFrame(rows)
    return df