"""
Data Loader Module
Handles dataset loading, validation, and preprocessing for the Amazon Product Review Sentiment Analysis project.
"""

import pandas as pd
import numpy as np
import os
from typing import Tuple, Optional, Dict, Any


def load_dataset(file_path: str) -> Optional[pd.DataFrame]:
    """
    Load a CSV dataset containing Amazon product reviews.
    
    Parameters:
    file_path (str): Path to the CSV file
    
    Returns:
    Optional[pd.DataFrame]: Loaded dataset or None if error
    """
    try:
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return None
        
        # Load the dataset
        df = pd.read_csv(file_path, encoding='utf-8')
        
        print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None


def validate_dataset(df: pd.DataFrame, text_column: str = 'review_text', label_column: str = 'sentiment') -> Tuple[bool, str]:
    """
    Validate the dataset structure and content.
    
    Parameters:
    df (pd.DataFrame): Dataset to validate
    text_column (str): Name of the review text column
    label_column (str): Name of the sentiment label column
    
    Returns:
    Tuple[bool, str]: (is_valid, message)
    """
    if df is None or df.empty:
        return False, "❌ Dataset is empty or None"
    
    if text_column not in df.columns:
        return False, f"❌ Text column '{text_column}' not found. Available columns: {list(df.columns)}"
    
    if label_column not in df.columns:
        return False, f"❌ Label column '{label_column}' not found. Available columns: {list(df.columns)}"
    
    # Check for completely empty reviews
    empty_reviews = df[text_column].isna().sum() + (df[text_column] == '').sum()
    total_reviews = len(df)
    
    if empty_reviews > 0:
        print(f"Warning: {empty_reviews} empty review records found out of {total_reviews} total")
    
    # Check for duplicate reviews
    duplicates = df.duplicated(subset=[text_column]).sum()
    if duplicates > 0:
        print(f"Information: {duplicates} duplicate reviews found")
    
    return True, "✅ Dataset validation passed"


def handle_missing_values(df: pd.DataFrame, text_column: str = 'review_text', label_column: str = 'sentiment') -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    
    Parameters:
    df (pd.DataFrame): Dataset to process
    text_column (str): Name of the review text column
    label_column (str): Name of the sentiment label column
    
    Returns:
    pd.DataFrame: Dataset with missing values handled
    """
    initial_count = len(df)
    
    # Drop rows where the review text is missing or empty
    df = df.dropna(subset=[text_column])
    df = df[df[text_column].str.strip() != '']
    
    # Drop rows where the label is missing
    df = df.dropna(subset=[label_column])
    
    removed_count = initial_count - len(df)
    if removed_count > 0:
        print(f"🧹 Removed {removed_count} records with missing values")
    
    return df


def remove_duplicates(df: pd.DataFrame, text_column: str = 'review_text') -> pd.DataFrame:
    """
    Remove duplicate reviews.
    
    Parameters:
    df (pd.DataFrame): Dataset to process
    text_column (str): Name of the review text column
    
    Returns:
    pd.DataFrame: Dataset with duplicates removed
    """
    initial_count = len(df)
    df = df.drop_duplicates(subset=[text_column], keep='first')
    removed_count = initial_count - len(df)
    
    if removed_count > 0:
        print(f"🔄 Removed {removed_count} duplicate reviews")
    
    return df


def convert_labels_to_numeric(df: pd.DataFrame, label_column: str = 'sentiment') -> pd.DataFrame:
    """
    Convert sentiment labels to numeric values.
    
    Parameters:
    df (pd.DataFrame): Dataset with text labels
    label_column (str): Name of the sentiment label column
    
    Returns:
    pd.DataFrame: Dataset with numeric labels
    """
    # Create mapping: positive -> 1, negative -> 0, neutral -> 2
    label_mapping = {'positive': 1, 'negative': 0, 'neutral': 2}
    
    # Check if labels are already numeric
    if df[label_column].dtype in [np.int64, np.int32, np.float64]:
        print("ℹ️  Labels are already numeric")
        return df
    
    # Convert labels to lowercase and map
    df[label_column] = df[label_column].astype(str).str.lower().map(label_mapping)
    
    # Check for unmapped labels
    unmapped = df[label_column].isna().sum()
    if unmapped > 0:
        print(f"Warning: {unmapped} labels could not be mapped. Checking original values...")
        unknown_labels = df[df[label_column].isna()][label_column].unique()
        print(f"   Unknown labels: {unknown_labels}")
        # Try to handle by extracting from text
        df = fallback_label_conversion(df, label_column)
    
    print(f"Labels converted: positive=1, negative=0, neutral=2")
    return df


def fallback_label_conversion(df: pd.DataFrame, label_column: str = 'sentiment') -> pd.DataFrame:
    """
    Fallback label conversion for unknown label formats.
    
    Parameters:
    df (pd.DataFrame): Dataset to process
    label_column (str): Name of the sentiment label column
    
    Returns:
    pd.DataFrame: Dataset with attempted label conversion
    """
    # Try to infer from common patterns
    df[label_column] = df[label_column].astype(str).str.lower()
    
    # Simple heuristic-based mapping
    positive_keywords = ['positive', 'good', 'great', 'excellent', 'love', 'best', 'recommended']
    negative_keywords = ['negative', 'poor', 'terrible', 'bad', 'worst', 'disappointed', 'avoid']
    
    def map_label(text):
        t = text.lower()
        if any(kw in t for kw in positive_keywords):
            return 'positive'
        elif any(kw in t for kw in negative_keywords):
            return 'negative'
        return text
    
    df[label_column] = df[label_column].apply(map_label)
    df[label_column] = df[label_column].map({'positive': 1, 'negative': 0, 'neutral': 2})
    
    return df


def get_dataset_info(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Get comprehensive dataset information.
    
    Parameters:
    df (pd.DataFrame): Dataset to analyze
    
    Returns:
    Dict[str, Any]: Dictionary containing dataset information
    """
    info = {
        'total_reviews': len(df),
        'columns': list(df.columns),
        'data_types': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'memory_usage': df.memory_usage(deep=True).sum(),
    }
    
    # Sentiment distribution if label column exists
    if 'sentiment' in df.columns:
        info['sentiment_distribution'] = df['sentiment'].value_counts().to_dict()
        info['sentiment_counts'] = df['sentiment'].value_counts()
    
    # Text column statistics
    if 'review_text' in df.columns:
        info['avg_review_length'] = df['review_text'].astype(str).apply(len).mean()
        info['max_review_length'] = df['review_text'].astype(str).apply(len).max()
    
    return info


def sample_dataset(df: pd.DataFrame, fraction: float = 0.1, random_state: int = 42) -> pd.DataFrame:
    """
        Take a reproducible sample of the dataset if it's large.
    
        Parameters:
        df (pd.DataFrame): Dataset to sample
        fraction (float): Fraction of data to sample (0-1)
        random_state (int): Random seed for reproducibility
        
        Returns:
        pd.DataFrame: Sampled dataset
    """
    if len(df) > 10000:
        print(f"Dataset is large ({len(df)} rows). Sampling {fraction*100:.1f}% for processing...")
        sampled_df = df.sample(frac=fraction, random_state=random_state)
        print(f"   Sampled {len(sampled_df)} reviews")
        return sampled_df
    else:
        return df


def save_processed_dataset(df: pd.DataFrame, file_path: str) -> bool:
    """
    Save a processed dataset to CSV.
    
    Parameters:
    df (pd.DataFrame): Dataset to save
    file_path (str): Output file path
    
    Returns:
    bool: True if saved successfully
    """
    try:
        df.to_csv(file_path, index=False, encoding='utf-8')
        print(f"Processed dataset saved to: {file_path}")
        return True
    except Exception as e:
        print(f"Error saving dataset: {e}")
        return False