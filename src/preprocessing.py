"""
Text Preprocessing Module
Handles text cleaning and normalization for the Amazon Product Review Sentiment Analysis project.

Performs:
- Convert text to lowercase
- Remove HTML tags
- Remove URLs
- Remove unnecessary special characters and numbers
- Remove extra spaces
- Tokenize and lemmatize text
- Preserve negation words (e.g., "not good" -> "not_good") so meaning is kept
"""

import re
import pandas as pd

# ---------------------------------------------------------------------------
# NLTK setup (best-effort). The app must keep working even without internet
# access or when NLTK corpora are missing. A simple regex fallback tokenizer
# is used when NLTK data cannot be loaded.
# ---------------------------------------------------------------------------
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize as nltk_word_tokenize
    from nltk.stem import WordNetLemmatizer

    _NLTK_AVAILABLE = True

    # Download required resources only if they are missing; never crash the app.
    _resources = [
        ('tokenizers/punkt_tab', 'punkt_tab'),
        ('tokenizers/punkt', 'punkt'),
        ('corpora/stopwords', 'stopwords'),
        ('corpora/wordnet', 'wordnet'),
    ]
    for finder, package in _resources:
        try:
            nltk.data.find(finder)
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception:
                # No internet / blocked download: fall back to the simple tokenizer.
                pass
except Exception:
    _NLTK_AVAILABLE = False


def _fallback_tokenize(text: str):
    """Simple regex-based tokenizer used when NLTK is unavailable."""
    return re.findall(r"[a-zA-Z']+", text)


class TextPreprocessor:
    """
    A comprehensive text preprocessing pipeline for NLP tasks.
    """

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer() if _NLTK_AVAILABLE else None
        self.stop_words = set(stopwords.words('english')) if _NLTK_AVAILABLE else set()
        # Negation words are kept because they flip sentiment (e.g. "not good").
        self.negation_words = {'not', 'no', 'never', 'none', 'nobody', 'nothing', 'nowhere'}
        self.preserved_words = {'not', 'no', 'never'}

    def _tokenize(self, text: str):
        if _NLTK_AVAILABLE:
            return nltk_word_tokenize(text)
        return _fallback_tokenize(text)

    def clean_text(self, text: str) -> str:
        """
        Clean text by removing HTML tags, URLs, special characters, and
        normalizing whitespace.

        Parameters:
        text (str): Raw review text

        Returns:
        str: Cleaned text
        """
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove HTML tags
        text = re.sub(r'<.*?>', ' ', text)

        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

        # Remove special characters and numbers (keep letters, spaces and apostrophes)
        text = re.sub(r"[^a-zA-Z\s']", ' ', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def tokenize_and_lemmatize(self, text: str) -> str:
        """
        Tokenize text and lemmatize while preserving negations.

        Parameters:
        text (str): Cleaned review text

        Returns:
        str: Processed text with lemmatized tokens
        """
        if not isinstance(text, str) or text.strip() == "":
            return ""

        tokens = self._tokenize(text)

        processed_tokens = []
        negate = False

        for token in tokens:
            token = token.lower()

            # Handle negation preservation
            if token in self.negation_words:
                negate = True
                processed_tokens.append(token)
                continue

            # Skip stopwords unless they are preserved negations
            if token in self.stop_words and token not in self.preserved_words:
                negate = False
                continue

            # Lemmatize the token
            if self.lemmatizer is not None:
                lemma = self.lemmatizer.lemmatize(token)
            else:
                lemma = token

            # If we were in a negation context, keep the negation marker
            if negate and lemma not in self.preserved_words:
                processed_tokens.append(f"not_{lemma}")
                negate = False  # Reset after applying negation
            else:
                processed_tokens.append(lemma)

        return " ".join(processed_tokens)

    def preprocess(self, text: str) -> str:
        """
        Full preprocessing pipeline: clean then tokenize/lemmatize.

        Parameters:
        text (str): Raw review text

        Returns:
        str: Fully preprocessed text
        """
        cleaned = self.clean_text(text)
        processed = self.tokenize_and_lemmatize(cleaned)
        return processed

    def show_examples(self, original_reviews: list, cleaned_reviews: list) -> None:
        """
        Print examples of original vs cleaned reviews (console use).

        Parameters:
        original_reviews (list): List of original review texts
        cleaned_reviews (list): List of cleaned review texts
        """
        print("\n" + "=" * 80)
        print("EXAMPLES: Original vs Cleaned Reviews")
        print("=" * 80)

        for i, (orig, clean) in enumerate(zip(original_reviews, cleaned_reviews), 1):
            print(f"\n{i}. Original:  {orig}")
            print(f"   Cleaned:   {clean}")

        print("\n" + "=" * 80)


# Preprocessor instance for convenience
_preprocessor = TextPreprocessor()


def preprocess_review(text: str) -> str:
    """
    Convenience function to preprocess a single review.

    Parameters:
    text (str): Raw review text

    Returns:
    str: Preprocessed review text
    """
    return _preprocessor.preprocess(text)


def preprocess_dataframe(df: pd.DataFrame, text_column: str = 'review_text') -> pd.DataFrame:
    """
    Preprocess all reviews in a DataFrame.

    Parameters:
    df (pd.DataFrame): Dataset with review text
    text_column (str): Name of the review text column

    Returns:
    pd.DataFrame: Dataset with preprocessed reviews
    """
    df = df.copy()
    df['cleaned_review'] = df[text_column].apply(preprocess_review)
    return df


def get_stopwords_info() -> set:
    """
    Get the set of English stopwords being used.

    Returns:
    set: Set of stopwords
    """
    return set(stopwords.words('english')) if _NLTK_AVAILABLE else set()
