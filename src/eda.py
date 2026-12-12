"""
Exploratory Data Analysis (EDA) Module
Generates insights and visualizations for the Amazon Product Review Sentiment Analysis project.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from collections import Counter
import os

warnings.filterwarnings('ignore')

# Set seaborn style and matplotlib parameters
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12


def plot_sentiment_distribution(df: pd.DataFrame, label_column: str = 'sentiment') -> None:
    """
    Plot sentiment distribution chart.

    Parameters:
    df (pd.DataFrame): Dataset with sentiment labels
    label_column (str): Name of the sentiment label column
    """
    if label_column not in df.columns:
        print(f"Column '{label_column}' not found in DataFrame")
        return

    # Convert numeric labels back to categories for visualization
    label_map = {0: 'Negative', 1: 'Positive', 2: 'Neutral'}
    if df[label_column].dtype in [np.int64, np.int32, np.float64]:
        df_plot = df.copy()
        df_plot[label_column] = df_plot[label_column].map(label_map)
    else:
        df_plot = df.copy()

    plt.figure(figsize=(10, 6))

    # Count plot
    ax = sns.countplot(data=df_plot, x=label_column,
                       order=df_plot[label_column].value_counts().index,
                       palette=['#e74c3c', '#2ecc71', '#f1c40f'])

    # Add counts on top of bars
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.0f}',
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=11, color='black')

    plt.title('Sentiment Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Sentiment', fontsize=12)
    plt.ylabel('Number of Reviews', fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_review_length_distribution(df: pd.DataFrame, text_column: str = 'review_text',
                                     label_column: str = 'sentiment') -> None:
    """
    Plot review length distribution.

    Parameters:
    df (pd.DataFrame): Dataset with review text and labels
    text_column (str): Name of the review text column
    label_column (str): Name of the sentiment label column
    """
    if text_column not in df.columns or label_column not in df.columns:
        print(f"Required columns not found")
        return

    # Calculate review lengths
    df_copy = df.copy()
    df_copy['review_length'] = df_copy[text_column].astype(str).apply(len)

    # Overall distribution
    plt.figure(figsize=(12, 6))
    sns.histplot(df_copy['review_length'], kde=True, bins=30, color='#3498db')
    plt.title('Review Length Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Review Length (number of characters)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.tight_layout()
    plt.show()

    # Distribution by sentiment
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df_copy, x=label_column, y='review_length',
                palette=['#e74c3c', '#2ecc71', '#f1c40f'])

    # Convert numeric labels for display
    label_map = {0: 'Negative', 1: 'Positive', 2: 'Neutral'}
    if df_copy[label_column].dtype in [np.int64, np.int32, np.float64]:
        df_copy['label_name'] = df_copy[label_column].map(label_map)
    else:
        df_copy['label_name'] = df_copy[label_column]

    # Reorder for better visualization
    ax = sns.boxplot(data=df_copy, x='label_name', y='review_length',
                     order=['Negative', 'Neutral', 'Positive'],
                     palette=['#e74c3c', '#f1c40f', '#2ecc71'])

    plt.title('Review Length by Sentiment', fontsize=14, fontweight='bold')
    plt.xlabel('Sentiment', fontsize=12)
    plt.ylabel('Review Length (characters)', fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_most_frequent_words(df: pd.DataFrame, text_column: str = 'review_text',
                             label_column: str = 'sentiment', top_n: int = 20) -> None:
    """
    Plot most frequently occurring words across the entire dataset.

    Parameters:
    df (pd.DataFrame): Dataset with review text
    text_column (str): Name of the review text column
    label_column (str): Name of the sentiment label column
    top_n (int): Number of most frequent words to display
    """
    if text_column not in df.columns:
        print(f"Column '{text_column}' not found")
        return

    # Combine all reviews and tokenize
    all_words = ' '
    for review in df[text_column].astype(str):
        all_words += review + ' '

    # Tokenize and filter
    words = all_words.lower().split()
    # Remove very short words
    words = [w for w in words if len(w) > 3]

    # Count frequencies
    word_counts = Counter(words)
    most_common = word_counts.most_common(top_n)

    # Plot
    if most_common:
        words_list, counts_list = zip(*most_common)
        plt.figure(figsize=(12, 6))
        sns.barplot(x=list(counts_list), y=list(words_list), palette='viridis')
        plt.title(f'Top {top_n} Most Frequent Words', fontsize=14, fontweight='bold')
        plt.xlabel('Frequency', fontsize=12)
        plt.ylabel('Words', fontsize=12)
        plt.tight_layout()
        plt.show()


def plot_words_by_sentiment(df: pd.DataFrame, text_column: str = 'review_text',
                             label_column: str = 'sentiment', top_n: int = 15) -> None:
    """
    Plot most frequent words by sentiment category.

    Parameters:
    df (pd.DataFrame): Dataset with review text and labels
    text_column (str): Name of the review text column
    label_column (str): Name of the sentiment label column
    top_n (int): Number of words to display per sentiment
    """
    if text_column not in df.columns or label_column not in df.columns:
        print(f"Required columns not found")
        return

    # Get label mapping for display
    label_map = {0: 'Negative', 1: 'Positive', 2: 'Neutral'}
    if df[label_column].dtype in [np.int64, np.int32, np.float64]:
        df_copy = df.copy()
        df_copy['label_name'] = df_copy[label_column].map(label_map)
    else:
        df_copy = df.copy()

    # Analyze words for each sentiment
    for sentiment in ['Negative', 'Positive', 'Neutral']:
        subset = df_copy[df_copy['label_name'] == sentiment]

        if len(subset) == 0:
            continue

        # Tokenize reviews in this sentiment
        all_words = ' '
        for review in subset[text_column].astype(str):
            all_words += review + ' '

        words = all_words.lower().split()
        words = [w for w in words if len(w) > 3]

        word_counts = Counter(words)
        most_common = word_counts.most_common(top_n)

        if not most_common:
            continue

        w, c = zip(*most_common)

        plt.figure(figsize=(10, 5))
        sns.barplot(x=list(c), y=list(w), palette='coolwarm' if sentiment in ['Positive', 'Negative'] else 'viridis')
        plt.title(f'Top {top_n} Words - {sentiment} Sentiment', fontsize=13, fontweight='bold')
        plt.xlabel('Frequency', fontsize=11)
        plt.ylabel('Words', fontsize=11)
        plt.tight_layout()
        plt.show()


def plot_correlation_analysis(df: pd.DataFrame, label_column: str = 'sentiment') -> None:
    """
    Plot correlation analysis between review characteristics.

    Parameters:
    df (pd.DataFrame): Dataset
    label_column (str): Name of the sentiment label column
    """
    if label_column not in df.columns:
        print(f"Column '{label_column}' not found")
        return

    # Create a copy with derived features
    df_copy = df.copy()
    df_copy['review_length'] = df_copy['review_text'].astype(str).apply(len)

    # Convert labels to numeric if needed
    if df_copy[label_column].dtype == object:
        label_map = {'positive': 1, 'negative': 0, 'neutral': 2}
        df_copy[label_column] = df_copy[label_column].astype(str).str.lower().map(label_map)

    # Correlation matrix
    numeric_df = df_copy[[label_column, 'review_length']].dropna()

    if len(numeric_df) > 1:
        plt.figure(figsize=(8, 6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f', linewidth=0.5)
        plt.title('Correlation Heatmap', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()


def display_dataset_summary(df: pd.DataFrame) -> None:
    """
    Display a comprehensive summary of the dataset.

    Parameters:
    df (pd.DataFrame): Dataset to summarize
    """
    print("\n" + "="*80)
    print("DATASET SUMMARY")
    print("="*80)

    # Basic info
    print(f"\n📊 Total Reviews: {len(df)}")

    # Columns
    print(f"\n📋 Columns: {', '.join(df.columns)}")

    # Sentiment distribution
    if 'sentiment' in df.columns:
        print(f"\n💚 Sentiment Distribution:")
        label_map = {0: 'Negative', 1: 'Positive', 2: 'Neutral'}
        if df['sentiment'].dtype in [np.int64, np.int32, np.float64]:
            for num, label in label_map.items():
                count = int((df['sentiment'] == num).sum())
                pct = count / len(df) * 100
                print(f"   {label}: {count} ({pct:.1f}%)")
        else:
            counts = df['sentiment'].value_counts()
            for label, count in counts.items():
                pct = count / len(df) * 100
                print(f"   {label}: {count} ({pct:.1f}%)")

    # Missing values
    missing = int(df.isnull().sum().sum())
    print(f"\n🔍 Missing Values: {missing}")

    # Duplicates
    duplicates = int(df.duplicated().sum())
    print(f"🔄 Duplicate Records: {duplicates}")

    # Memory usage
    print(f"💾 Memory Usage: {df.memory_usage(deep=True).sum() / 1024:.1f} KB")

    print("\n" + "="*80 + "\n")