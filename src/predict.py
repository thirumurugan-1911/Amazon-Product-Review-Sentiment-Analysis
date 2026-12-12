"""
Sentiment Prediction Module
Handles sentiment prediction for new product reviews using trained models.

The prediction is made with the actual trained Scikit-learn pipeline
(TF-IDF vectorizer + classifier), never with hardcoded conditions.
"""

import joblib
import warnings
from typing import Dict, Any, List, Optional

warnings.filterwarnings('ignore')

LABEL_MAP = {0: 'Negative', 1: 'Positive'}


class SentimentPredictor:
    """
    A class for predicting sentiment of product reviews using trained ML models.
    """

    def __init__(self, model_path: str = 'models/sentiment_model.pkl'):
        self.model_path = model_path
        self.pipeline: Optional[Any] = None
        self.label_map = LABEL_MAP
        self.reverse_label_map = {'Negative': 0, 'Positive': 1}

        # Load the model (best-effort; predict will report an error if missing)
        self.load_model()

    def load_model(self) -> bool:
        """
        Load the trained model pipeline from disk.

        Returns:
        bool: True if model loaded successfully
        """
        try:
            import os
            if not os.path.exists(self.model_path):
                print(f"[INFO] Model file not found: {self.model_path}")
                self.pipeline = None
                return False

            self.pipeline = joblib.load(self.model_path)
            print(f"[INFO] Model loaded from: {self.model_path}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to load model from {self.model_path}: {e}")
            self.pipeline = None
            return False

    def predict_single(self, review_text: str) -> Dict[str, Any]:
        """
        Predict sentiment for a single review.

        Parameters:
        review_text (str): Raw review text

        Returns:
        Dict containing prediction results
        """
        if self.pipeline is None:
            print("[ERROR] No model loaded. Cannot make predictions.")
            return {
                'sentiment': 'Error',
                'confidence': 0.0,
                'probabilities': {'Negative': 0.0, 'Positive': 0.0},
                'raw_prediction': None,
                'cleaned_text': ''
            }

        if not isinstance(review_text, str) or review_text.strip() == '':
            return {
                'sentiment': 'Empty',
                'confidence': 0.0,
                'probabilities': {'Negative': 0.0, 'Positive': 0.0},
                'raw_prediction': None,
                'cleaned_text': ''
            }

        # Make prediction on the RAW text. The pipeline's TF-IDF vectorizer
        # handles lowercasing and stop-word removal consistently with training.
        prediction = self.pipeline.predict([review_text])[0]
        probabilities = self.pipeline.predict_proba([review_text])[0]

        # Convert prediction to label
        sentiment = self.label_map.get(int(prediction), 'Unknown')

        # Get confidence (probability of the predicted class)
        confidence = float(probabilities[int(prediction)])

        # Get probabilities for both classes
        prob_negative = float(probabilities[0]) if len(probabilities) > 0 else 0.0
        prob_positive = float(probabilities[1]) if len(probabilities) > 1 else 0.0

        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'probabilities': {
                'Negative': prob_negative,
                'Positive': prob_positive
            },
            'raw_prediction': int(prediction),
            'cleaned_text': ''
        }

    def predict_multiple(self, review_texts: List[str]) -> List[Dict[str, Any]]:
        """
        Predict sentiment for multiple reviews.

        Parameters:
        review_texts (list): List of review text strings

        Returns:
        list: List of prediction results dictionaries
        """
        if self.pipeline is None:
            print("[ERROR] No model loaded. Cannot make predictions.")
            return []

        if not review_texts:
            return []

        results = []
        for text in review_texts:
            result = self.predict_single(text)
            results.append(result)

        return results

    def predict_with_cleaning(self, review_text: str) -> Dict[str, Any]:
        """
        Predict sentiment and return the cleaned text for display.

        The prediction itself is made on the raw text through the trained
        pipeline (consistent with training). The cleaned text is only shown
        to the user so they can see the preprocessing result.

        Parameters:
        review_text (str): Raw review text

        Returns:
        Dict containing prediction results with cleaned text
        """
        from src.preprocessing import preprocess_review

        cleaned_text = preprocess_review(review_text)

        # Predict on the raw text so features match training
        result = self.predict_single(review_text)

        result['original_text'] = review_text
        result['cleaned_text'] = cleaned_text

        return result

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.

        Returns:
        Dict containing model information
        """
        if self.pipeline is None:
            return {'error': 'No model loaded'}

        steps = list(self.pipeline.named_steps.keys())

        try:
            tfidf = self.pipeline.named_steps['tfidf']
            vocab_size = len(tfidf.vocabulary_)
        except Exception:
            vocab_size = 'Unknown'

        return {
            'model_type': type(self.pipeline.named_steps['classifier']).__name__,
            'vectorizer_type': type(self.pipeline.named_steps.get('tfidf', object())).__name__
            if 'tfidf' in self.pipeline.named_steps else 'Unknown',
            'pipeline_steps': steps,
            'vocabulary_size': vocab_size,
            'label_mapping': self.label_map
        }


def predict_review(review_text: str, model_path: str = 'models/sentiment_model.pkl') -> Dict[str, Any]:
    """
    Convenience function to predict sentiment of a single review.

    Parameters:
    review_text (str): Raw review text
    model_path (str): Path to the trained model

    Returns:
    Dict containing prediction results
    """
    predictor = SentimentPredictor(model_path)
    return predictor.predict_single(review_text)


def batch_predict(
    review_texts: List[str],
    model_path: str = 'models/sentiment_model.pkl'
) -> List[Dict[str, Any]]:
    """
    Convenience function to predict sentiment for multiple reviews.

    Parameters:
    review_texts (list): List of review text strings
    model_path (str): Path to the trained model

    Returns:
    list: List of prediction results
    """
    predictor = SentimentPredictor(model_path)
    return predictor.predict_multiple(review_texts)
