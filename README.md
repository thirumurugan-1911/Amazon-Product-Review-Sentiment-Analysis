# Amazon Product Review Sentiment Analysis

## Project Overview

**Amazon Product Review Sentiment Analysis** is a machine learning application that automatically classifies Amazon product customer reviews as either Positive or Negative sentiment. The application uses Natural Language Processing (NLP) techniques and classification models to analyze review text and predict its sentiment.

This is a Week 3 internship project developed as a complete, professional, beginner-friendly sentiment analysis system.

## Problem Statement

Customer reviews are critical for e-commerce success, but manually analyzing thousands of reviews is impractical. There is a need for automated sentiment analysis to help businesses understand customer feedback, identify product issues, and improve customer satisfaction.

## Objectives

- Build a machine learning pipeline that analyzes Amazon product reviews
- Classify reviews into Positive and Negative sentiment categories
- Provide a user-friendly web interface for sentiment prediction
- Enable dataset management and exploratory data analysis
- Train and compare multiple classification models
- Generate comprehensive evaluation metrics and visualizations

## Technologies Used

- **Python 3**: Core programming language
- **Pandas**: Data processing and manipulation
- **NumPy**: Numerical operations and array processing
- **Scikit-learn**: Machine learning algorithms, model training, and evaluation
- **NLTK**: Natural language text processing, tokenization, and stop-word removal
- **Matplotlib**: Static data visualization
- **Seaborn**: Statistical data visualization
- **Plotly**: Interactive visualizations
- **Streamlit**: Professional web application interface

## Dataset

**Amazon Reviews Polarity Dataset** (or similar publicly available Amazon review dataset)

- Contains product reviews from Amazon
- Each review includes text and sentiment label
- Sentiment labels: positive, negative, neutral
- Can upload custom CSV datasets via the web interface

### Sample Dataset Format

The application includes a sample dataset with the following structure:

| review_id | review_text | sentiment |
|-----------|-------------|-----------|
| 1 | "The product quality is excellent..." | positive |
| 2 | "Very poor quality..." | negative |
| ... | ... | ... |

**CSV Columns:**
- `review_id`: Unique review identifier
- `review_text`: The customer review text
- `sentiment`: Sentiment label (positive, negative, neutral)

**Download Instructions:**
- Sample dataset included in `data/sample_reviews.csv`
- Or upload your own CSV file with the same column structure
- Ensure the CSV encodes sentiment labels as: positive, negative, neutral

## Project Architecture

```
amazon-review-sentiment-analysis/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── .gitignore               # Git ignore file
│
├── data/
│   └── sample_reviews.csv    # Sample dataset
│
├── models/
│   └── sentiment_model.pkl  # Trained model pipeline
│
├── notebooks/
│   └── sentiment_analysis.ipynb  # Google Colab notebook
│
├── src/
│   ├── data_loader.py       # Data loading and validation module
│   ├── preprocessing.py     # Text preprocessing pipeline
│   ├── eda.py              # Exploratory Data Analysis module
│   ├── train_model.py      # Model training and comparison
│   ├── evaluate_model.py   # Model evaluation module
│   └── predict.py          # Sentiment prediction module
│
└── outputs/
    ├── confusion_matrix.png # Confusion matrix visualization
    └── model_comparison.png # Model comparison chart
```

## Installation Instructions

### Prerequisites

- Python 3.8 or higher
- pip package manager

> **Note for Windows:** On some systems the `pip` command is not directly on PATH. If `pip` is not recognized, use `python -m pip` instead:

```bash
python -m pip install -r requirements.txt
```

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/amazon-review-sentiment-analysis.git
cd amazon-review-sentiment-analysis
```

### Step 2: Install Dependencies

```bash
# If 'pip' is not recognized, use 'python -m pip' instead
pip install -r requirements.txt
```

### Step 3: Download NLTK Data (Automatic)

The application automatically downloads required NLTK data on first run:
-punkt tokenizer
-stopwords corpus
-wordnet corpus

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

## How to Run the Application

1. **Start the application**: `streamlit run app.py`
2. **Navigate the sidebar**: Use the menu to switch between sections
3. **Load a dataset**: Upload a CSV file or use the sample dataset
4. **Explore data**: View sentiment distribution, review lengths, and word frequencies
5. **Train models**: Train Logistic Regression and Naive Bayes models
6. **Evaluate performance**: View accuracy, precision, recall, and F1-score
7. **Predict sentiment**: Enter reviews and get sentiment predictions
8. **About**: Learn more about the project

## Machine Learning Workflow

### 1. Data Loading
- Load CSV dataset using Pandas
- Validate dataset structure (review text and sentiment columns)
- Handle missing values and remove duplicates
- Convert sentiment labels to numeric values (positive=1, negative=0, neutral=2)
- Sample large datasets reproducibly

### 2. Data Preprocessing
- Convert text to lowercase
- Remove HTML tags
- Remove special characters and numbers
- Remove extra whitespace
- Tokenize and lemmatize text
- Preserve negation words (e.g., "not good")

### 3. Feature Extraction
- TF-IDF Vectorizer with unigrams and bigrams
- Maximum 5,000 features
- English stop-word removal
- Sublinear term frequency scaling

### 4. Model Training
- Stratified train-test split (80/20)
- Train two classification algorithms:
  - **Logistic Regression**: Linear model for text classification
  - **Multinomial Naive Bayes**: Probabilistic classifier
- Set random_state for reproducibility

### 5. Model Evaluation
- Evaluate using multiple metrics:
  - **Accuracy**: Overall correctness
  - **Precision**: True positive rate
  - **Recall**: Sensitivity
  - **F1-Score**: Harmonic mean of precision and recall
- Generate confusion matrix
- Create classification report

### 6. Model Saving
- Save trained pipeline using Joblib
- Load model for future predictions
- Persist model at `models/sentiment_model.pkl`

## Model Evaluation Results

The application trains and compares two models:

1. **Logistic Regression**
   - Strengths: Good for high-dimensional text data, interpretable coefficients
   - Typically achieves strong performance on sentiment analysis tasks

2. **Multinomial Naive Bayes**
   - Strengths: Fast training, works well with TF-IDF features
   - Baseline model for comparison

**Evaluation Metrics** (computed at runtime on your dataset):
- **Accuracy**: Overall correctness — fraction of reviews classified correctly
- **Precision**: Of the reviews predicted Positive, how many were actually Positive
- **Recall**: Of the reviews that were actually Positive, how many were identified
- **F1-Score**: Harmonic mean of Precision and Recall — a balanced single measure

The best-performing model is selected automatically based on F1-score.
Actual metric values depend on the dataset you load and are shown in the
"Model Training" and "Model Evaluation" sections of the app.

## Sample Predictions

### Positive Review Example
**Input:** "The product quality is excellent. I really love this product!"
**Expected Output:** Positive (High confidence)

### Negative Review Example
**Input:** "Very poor quality. The product stopped working after two days."
**Expected Output:** Negative (High confidence)

### Prediction Confidence
The model provides prediction confidence (probability) for both Negative and Positive classes, allowing users to understand the model's certainty.

## Future Improvements

- Support for more sentiment categories (e.g., neutral, mixed)
- Integration with real Amazon API data
- Deep learning models (BERT, LSTM) for improved accuracy
- Multi-language support
- Aspect-based sentiment analysis
- Real-time review monitoring dashboard

## 👤 Author Information

**Name:** Thirumurugan B  
**GitHub:** https://github.com/thirumurugan-1911  
**LinkedIn:** https://www.linkedin.com/in/thirumurugan-b-302800380                                                                                          
**Email:** thiru191127@gmail.com  

---

## License

This project is for educational and internship purposes.
