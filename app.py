"""
Amazon Product Review Sentiment Analysis Application
====================================================

A professional Streamlit web application for analyzing Amazon product reviews
and automatically classifying them into Positive or Negative sentiment.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import warnings

# Local imports
from src.data_loader import (
    load_dataset, validate_dataset, handle_missing_values, 
    remove_duplicates, convert_labels_to_numeric, get_dataset_info, 
    sample_dataset, save_processed_dataset
)
from src.preprocessing import preprocess_dataframe, preprocess_review, get_stopwords_info
from src.eda import (
    plot_sentiment_distribution, plot_review_length_distribution,
    plot_most_frequent_words, plot_words_by_sentiment,
    plot_correlation_analysis, display_dataset_summary
)
from src.train_model import (
    create_pipeline, train_models, evaluate_single_model,
    save_model, get_feature_importance
)
from src.evaluate_model import (
    plot_confusion_matrix, plot_model_comparison, plot_metric_comparison,
    generate_classification_report_text, evaluate_and_visualize,
    create_metrics_dataframe
)
from src.predict import predict_review, batch_predict, SentimentPredictor

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Amazon Product Review Sentiment Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    :root {
        --primary-color: #2c3e50;
        --secondary-color: #3498db;
        --accent-color: #e74c3c;
        --success-color: #2ecc71;
        --background-color: #f8f9fa;
        --card-background: #ffffff;
        --text-color: #2c3e50;
    }
    
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    h1, h2, h3 {
        color: var(--primary-color) !important;
    }
    
    .stButton > button {
        width: 100%;
        background: var(--secondary-color);
        color: white;
        border: none;
        border-radius: 4px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        transition: background 0.3s;
    }
    
    .stButton > button:hover {
        background: #2980b9;
    }
    
    .stTextInput > div > div > input {
        border: 2px solid #ddd;
        border-radius: 4px;
        padding: 0.5rem;
    }
    
    .metric-card {
        background: var(--card-background);
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
        margin: 0.5rem 0;
    }
    
    .positive-sentiment {
        color: var(--success-color);
        font-weight: 500;
    }
    
    .negative-sentiment {
        color: var(--accent-color);
        font-weight: 500;
    }
    
    .sidebar .sidebar-content {
        background: var(--background-color);
    }
    
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        color: var(--text-color);
    }
    </style>
""", unsafe_allow_html=True)


# Initialize session state
if 'dataset_loaded' not in st.session_state:
    st.session_state.dataset_loaded = False
if 'df' not in st.session_state:
    st.session_state.df = None
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = None
if 'evaluation_results' not in st.session_state:
    st.session_state.evaluation_results = None
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []
if 'model_pipeline' not in st.session_state:
    st.session_state.model_pipeline = None


def sidebar_navigation():
    """Create sidebar navigation menu."""
    st.sidebar.title("📊 Navigation")
    st.sidebar.markdown("---")
    
    pages = [
        "🏠 Home Dashboard",
        "📁 Dataset Explorer", 
        "🧹 Data Preprocessing",
        "📈 Exploratory Data Analysis",
        "🤖 Model Training",
        "📊 Model Evaluation",
        "🔍 Sentiment Prediction",
        "ℹ️ About Project"
    ]
    
    # Use radio for navigation
    selection = st.sidebar.radio("Go to", pages, index=0)
    
    st.sidebar.markdown("---")
    st.sidebar.caption("Amazon Product Review Sentiment Analysis")
    st.sidebar.caption("Week 3 Internship Project")
    
    return selection


def load_data_section():
    """Handle dataset loading in the sidebar."""
    st.sidebar.header("📁 Dataset Upload")
    
    # Option to use sample dataset
    if st.sidebar.button("Load Sample Dataset"):
        sample_path = "data/sample_reviews.csv"
        if os.path.exists(sample_path):
            df = load_dataset(sample_path)
            if df is not None:
                valid, message = validate_dataset(df)
                if valid:
                    df = handle_missing_values(df)
                    df = remove_duplicates(df)
                    df = convert_labels_to_numeric(df)
                    df = sample_dataset(df)
                    
                    st.session_state.df = df
                    st.session_state.dataset_loaded = True
                    st.sidebar.success("✅ Sample dataset loaded successfully!")
                    st.rerun()
                else:
                    st.sidebar.error(message)
        else:
            st.sidebar.error("Sample dataset not found!")


def home_dashboard():
    """Home Dashboard section."""
    st.title("📊 Amazon Product Review Sentiment Analyzer")
    st.markdown("### AI-Powered Sentiment Classification for Customer Reviews")
    
    # Intro section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        This application analyzes Amazon product reviews and automatically classifies 
        them into Positive or Negative sentiment using Machine Learning.
        
        **Features:**
        - 📁 Upload and explore review datasets
        - 🧹 Text preprocessing and cleaning
        - 📊 Exploratory Data Analysis
        - 🤖 Train classification models (Logistic Regression & Naive Bayes)
        - 📊 Evaluate model performance
        - 🔍 Predict sentiment for new reviews
        """)
    
    with col2:
        st.image("https://cdn.pixabay.com/photo/2016/11/14/12/15/review-1818735_1280.png", 
                 width=250, caption="Review Analysis")
    
    st.markdown("---")
    
    # Quick stats if dataset loaded
    if st.session_state.dataset_loaded and st.session_state.df is not None:
        df = st.session_state.df
        st.subheader("Quick Stats")
        
        col_a, col_b, col_c = st.columns(3)
        
        # Total reviews
        total = len(df)
        with col_a:
            st.metric("Total Reviews", f"{total:,}")
        
        # Sentiment counts
        if 'sentiment' in df.columns:
            if df['sentiment'].dtype in [np.int64, np.int32]:
                pos = (df['sentiment'] == 1).sum()
                neg = (df['sentiment'] == 0).sum()
            else:
                pos = (df['sentiment'] == 'positive').sum()
                neg = (df['sentiment'] == 'negative').sum()
            
            with col_b:
                st.metric("Positive", f"{pos:,}")
            with col_c:
                st.metric("Negative", f"{neg:,}")
    
    # Quick prediction demo
    st.subheader("💡 Quick Test")
    test_review = st.text_area("Enter a review to test:", 
                               "The product quality is excellent. I really love this product!",
                               height=100)
    
    if st.button("Analyze Review", type="primary"):
        if st.session_state.dataset_loaded and st.session_state.model_pipeline is not None:
            result = predict_review(test_review, "models/sentiment_model.pkl")
            if result['sentiment'] != 'Error':
                sentiment_color = "green" if result['sentiment'] == 'Positive' else "red"
                st.markdown(f"""
                <div style='padding: 1rem; border-radius: 8px; background: #f0f8f0; 
                            border: 2px solid {sentiment_color}; margin: 1rem 0'>
                    <h4 style='color: {sentiment_color}; margin: 0;'>Result: {result['sentiment']}</h4>
                    <p style='margin: 0.5rem 0;'>Confidence: {result['confidence']:.2%}</p>
                    <p style='font-size: 0.9rem; margin: 0.5rem 0;'> 
                       Negative: {result['probabilities']['Negative']:.2%} | 
                       Positive: {result['probabilities']['Positive']:.2%}
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.error("❌ Model not trained yet. Please train a model first.")
        else:
            st.warning("⚠️ No dataset loaded or model not trained.")


def dataset_explorer():
    """Dataset Explorer section."""
    st.title("📁 Dataset Explorer")
    st.markdown("Explore and manage the Amazon product review dataset.")
    
    # File upload
    st.subheader("Upload Dataset")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, encoding='utf-8')
        st.session_state.df = df
        st.session_state.dataset_loaded = True
        
        valid, message = validate_dataset(df)
        if valid:
            st.success(message)
            # Process the dataset
            df = handle_missing_values(df)
            df = remove_duplicates(df)
            df = convert_labels_to_numeric(df)
            st.session_state.df = df
            
            # Display info
            info = get_dataset_info(df)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Reviews", info['total_reviews'])
            with col2:
                if 'sentiment_distribution' in info:
                    pos = info['sentiment_distribution'].get(1, 0)
                    neg = info['sentiment_distribution'].get(0, 0)
                    st.metric("Positive", f"{pos:,}")
            with col3:
                st.metric("Negative", f"{neg:,}")
            
            st.rerun()
    
    # Sample dataset option
    st.subheader("Or Use Sample Dataset")
    if st.button("Load Sample Reviews"):
        sample_path = "data/sample_reviews.csv"
        if os.path.exists(sample_path):
            df = load_dataset(sample_path)
            if df is not None:
                valid, message = validate_dataset(df)
                if valid:
                    df = handle_missing_values(df)
                    df = remove_duplicates(df)
                    df = convert_labels_to_numeric(df)
                    df = sample_dataset(df)
                    st.session_state.df = df
                    st.session_state.dataset_loaded = True
                    st.success("✅ Sample dataset loaded successfully!")
                    st.rerun()
                else:
                    st.error(message)
        else:
            st.error("Sample dataset not found!")
    
    # Display dataset if loaded
    if st.session_state.dataset_loaded and st.session_state.df is not None:
        df = st.session_state.df
        
        st.subheader("📋 Dataset Overview")
        
        # Display basic info
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.write("**Preview:**")
            st.dataframe(df.head(10), use_container_width=True)
        
        with col2:
            info = get_dataset_info(df)
            st.write("**Dataset Info:**")

            # Top metric cards
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Total Reviews", f"{info['total_reviews']:,}")
            with m2:
                st.metric("Total Columns", len(df.columns))
            with m3:
                total_missing = int(df.isnull().sum().sum())
                st.metric("Total Missing", f"{total_missing:,}")

            # Column details table
            st.write("**Column Details**")

            def _dtype_label(dtype) -> str:
                """Convert a pandas dtype into a readable label."""
                if pd.api.types.is_integer_dtype(dtype):
                    return "Integer"
                if pd.api.types.is_float_dtype(dtype):
                    return "Float"
                if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
                    return "Text"
                if pd.api.types.is_bool_dtype(dtype):
                    return "Boolean"
                if pd.api.types.is_datetime64_any_dtype(dtype):
                    return "DateTime"
                return str(dtype)

            col_rows = []
            missing_series = df.isnull().sum()
            for col in df.columns:
                col_rows.append({
                    "Column": col,
                    "Data Type": _dtype_label(df[col].dtype),
                    "Non-Null": int(df[col].notna().sum()),
                    "Missing": int(missing_series[col]),
                })

            col_df = pd.DataFrame(col_rows)
            col_df["Missing %"] = (col_df["Missing"] / max(len(df), 1) * 100).round(1)
            col_df["Data Status"] = col_df["Missing"].apply(
                lambda m: "Complete" if m == 0 else "Missing Data"
            )

            st.dataframe(
                col_df[["Column", "Data Type", "Non-Null", "Missing"]],
                use_container_width=True,
                hide_index=True,
            )

            # Missing values summary table
            st.write("**Missing Values Summary**")
            miss_df = col_df.copy()
            miss_df["Missing %"] = miss_df["Missing %"].map(lambda x: f"{x:.1f}%")
            st.dataframe(
                miss_df[["Column", "Missing", "Missing %", "Data Status"]],
                use_container_width=True,
                hide_index=True,
            )

            # Overall summary metrics
            st.write("**Dataset Summary**")
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                st.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")
            with s2:
                mem_kb = df.memory_usage(deep=True).sum() / 1024
                st.metric("Memory Usage", f"{mem_kb:.1f} KB")
            with s3:
                st.metric("Complete Columns", f"{int((col_df['Missing'] == 0).sum())}")
            with s4:
                st.metric("Columns with Missing", f"{int((col_df['Missing'] > 0).sum())}")
        
        # Sentiment distribution
        if 'sentiment' in df.columns:
            st.subheader("📊 Sentiment Distribution")
            
            if df['sentiment'].dtype in [np.int64, np.int32]:
                label_map = {0: 'Negative', 1: 'Positive', 2: 'Neutral'}
                df_plot = df.copy()
                df_plot['sentiment_name'] = df_plot['sentiment'].map(label_map)
            elif df['sentiment'].dtype == object:
                label_map = {'negative': 'Negative', 'positive': 'Positive', 'neutral': 'Neutral'}
                df_plot = df.copy()
                df_plot['sentiment_name'] = df_plot['sentiment'].str.lower().map(label_map)
            else:
                df_plot = df.copy()
                df_plot['sentiment_name'] = df_plot['sentiment']
            
            fig = px.pie(df_plot, names='sentiment_name', 
                         title='Review Sentiment Distribution',
                         color_discrete_map={'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#f1c40f'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Review length stats
        if 'review_text' in df.columns:
            df['review_length'] = df['review_text'].astype(str).apply(len)
            st.subheader("📝 Review Length Statistics")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Average Length", f"{df['review_length'].mean():.0f} chars")
            with col2:
                st.metric("Shortest Review", f"{df['review_length'].min():.0f} chars")
            with col3:
                st.metric("Longest Review", f"{df['review_length'].max():.0f} chars")


def data_preprocessing():
    """Data Preprocessing section."""
    st.title("🧹 Data Preprocessing")
    st.markdown("Text cleaning and preprocessing pipeline for Amazon reviews.")
    
    if not st.session_state.dataset_loaded or st.session_state.df is None:
        st.warning("⚠️ No dataset loaded. Please load a dataset first from the Dataset Explorer page.")
        return
    
    df = st.session_state.df
    
    st.subheader("Original Reviews vs Cleaned Reviews")
    
    # Show examples
    sample_size = min(5, len(df))
    sample_df = df.sample(n=sample_size, random_state=42)
    
    original_reviews = sample_df['review_text'].astype(str).tolist()
    
    # Apply preprocessing
    cleaned_reviews = []
    for review in original_reviews:
        cleaned = preprocess_review(review)
        cleaned_reviews.append(cleaned)
    
    # Display examples
    preprocessor = __import__('src.preprocessing', fromlist=['TextPreprocessor']).TextPreprocessor()
    preprocessor.show_examples(original_reviews, cleaned_reviews)
    
    # Preprocess entire dataset
    if st.button("🔄 Preprocess All Reviews"):
        with st.spinner("Preprocessing reviews..."):
            df = preprocess_dataframe(df, text_column='review_text')
            st.session_state.df = df
            st.success("✅ All reviews preprocessed successfully!")
            st.rerun()
    
    # Show preprocessed data preview
    if 'cleaned_review' in df.columns:
        st.subheader("Preprocessed Data Preview")
        st.dataframe(df[['review_id', 'review_text', 'cleaned_review', 'sentiment']].head(), use_container_width=True)
    
    # Show preprocessing statistics
    st.subheader("Preprocessing Statistics")
    
    col1, col2, col3 = st.columns(3)
    
    # Count of cleaned reviews
    if 'cleaned_review' in df.columns:
        non_empty_cleaned = df['cleaned_review'].astype(str).str.strip().ne('').sum()
        with col1:
            st.metric("Reviews Preprocessed", f"{non_empty_cleaned}/{len(df)}")
    
    # Show word count comparison
    if 'cleaned_review' in df.columns:
        df['original_len'] = df['review_text'].astype(str).apply(len)
        df['cleaned_len'] = df['cleaned_review'].astype(str).apply(len)
        
        with col2:
            reduction = ((df['original_len'].mean() - df['cleaned_len'].mean()) / df['original_len'].mean() * 100)
            st.metric("Avg Reduction", f"{reduction:.1f}%")
        
        with col3:
            st.metric("Avg Original Length", f"{df['original_len'].mean():.0f} chars")
            st.metric("Avg Cleaned Length", f"{df['cleaned_len'].mean():.0f} chars")


def exploratory_data_analysis():
    """Exploratory Data Analysis section."""
    st.title("📈 Exploratory Data Analysis")
    st.markdown("Analyze and visualize Amazon review sentiment data.")
    
    if not st.session_state.dataset_loaded or st.session_state.df is None:
        st.warning("⚠️ No dataset loaded. Please load a dataset first.")
        return
    
    df = st.session_state.df
    
    # Dataset Summary
    display_dataset_summary(df)
    
    # Sentiment Distribution Chart
    st.subheader("📊 Sentiment Distribution")
    if 'sentiment' in df.columns:
        if df['sentiment'].dtype in [np.int64, np.int32]:
            label_map = {0: 'Negative', 1: 'Positive', 2: 'Neutral'}
            df_plot = df.copy()
            df_plot['sentiment_name'] = df_plot['sentiment'].map(label_map)
        elif df['sentiment'].dtype == object:
            label_map = {'negative': 'Negative', 'positive': 'Positive', 'neutral': 'Neutral'}
            df_plot = df.copy()
            df_plot['sentiment_name'] = df_plot['sentiment'].str.lower().map(label_map)
        else:
            df_plot = df.copy()
            df_plot['sentiment_name'] = df_plot['sentiment']
        
        fig = px.pie(df_plot, names='sentiment_name', 
                     title='Review Sentiment Distribution',
                     color_discrete_map={'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#f1c40f'})
        st.plotly_chart(fig, use_container_width=True)
    
    # Review Length Distribution
    st.subheader("📝 Review Length Distribution")
    if 'review_text' in df.columns:
        df_copy = df.copy()
        df_copy['review_length'] = df_copy['review_text'].astype(str).apply(len)
        
        # Overall histogram
        fig = px.histogram(df_copy, x='review_length', nbins=30, 
                          title='Review Length Distribution',
                          labels={'review_length': 'Review Length (characters)', 'count': 'Frequency'},
                          color='sentiment' if 'sentiment' in df_copy.columns else None,
                          color_discrete_map={'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#f1c40f'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Box plot by sentiment
        if 'sentiment' in df.columns:
            sentiment_col = df['sentiment']
            if sentiment_col.dtype in [np.int64, np.int32]:
                x_values = sentiment_col.astype(str)
            elif sentiment_col.dtype == object:
                x_values = sentiment_col.astype(str)
            else:
                x_values = sentiment_col.astype(str)
            fig = px.box(df_copy, x=x_values, 
                        y='review_length',
                        title='Review Length by Sentiment',
                        labels={'sentiment': 'Sentiment', 'review_length': 'Review Length (chars)'})
            st.plotly_chart(fig, use_container_width=True)
    
    # Most frequent words
    st.subheader("🌟 Most Frequent Words")
    if 'review_text' in df.columns:
        top_n = st.slider("Number of words to display", 10, 50, 20)
        plot_most_frequent_words(df, text_column='review_text', top_n=top_n)
    
    # Words by sentiment
    st.subheader("🌟 Top Words by Sentiment")
    if 'review_text' in df.columns and 'sentiment' in df.columns:
        plot_words_by_sentiment(df, text_column='review_text', top_n=15)


def model_training():
    """Model Training section."""
    st.title("🤖 Model Training")
    st.markdown("Train and compare classification models for sentiment analysis.")
    
    if not st.session_state.dataset_loaded or st.session_state.df is None:
        st.warning("⚠️ No dataset loaded. Please load a dataset first.")
        return
    
    df = st.session_state.df
    
    # Check if required columns exist
    if 'review_text' not in df.columns or 'sentiment' not in df.columns:
        st.error("❌ Dataset must contain 'review_text' and 'sentiment' columns.")
        return
    
    # Prepare data
    X = df['review_text'].astype(str)
    
    # Convert labels to numeric if needed
    if df['sentiment'].dtype == object:
        label_map = {'positive': 1, 'negative': 0, 'neutral': 2}
        y = df['sentiment'].astype(str).str.lower().map(label_map)
    elif df['sentiment'].dtype in [np.int64, np.int32]:
        y = df['sentiment']
    else:
        # Try to convert string labels
        try:
            y = df['sentiment'].astype(str).str.lower()
            label_map = {'positive': 1, 'negative': 0, 'neutral': 2}
            y = y.map(label_map)
        except:
            y = df['sentiment'].astype(int)
    
    # Remove any NaN values
    mask = X.notna() & y.notna()
    X = X[mask]
    y = y[mask]
    
    st.subheader("📊 Data Split")
    test_size = st.slider("Test set size (%)", 10, 50, 20) / 100
    random_state = st.number_input("Random State", min_value=1, max_value=1000, value=42)
    
    # Train models
    if st.button("🚀 Train Models", type="primary"):
        with st.spinner("Training models..."):
            try:
                trained_models, f1_scores, evaluation_results = train_models(
                    X, y, test_size=test_size, random_state=int(random_state)
                )
                
                st.session_state.trained_models = trained_models
                st.session_state.evaluation_results = evaluation_results
                st.session_state.model_pipeline = trained_models.get('logistic_regression')
                
                # Display results
                st.success("✅ Models trained successfully!")
                
                # Model comparison
                st.subheader("📊 Model Comparison")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig = go.Figure(data=[
                        go.Bar(name='F1-Score', x=['Logistic Regression', 'Naive Bayes'], y=list(f1_scores.values())),
                        go.Bar(name='Accuracy', x=['Logistic Regression', 'Naive Bayes'], y=[eval_result['accuracy'] for eval_result in evaluation_results.values()])
                    ])
                    fig.update_layout(barmode='group', title='Model Comparison')
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Create metrics dataframe
                    metrics_df = create_metrics_dataframe(evaluation_results)
                    st.dataframe(metrics_df, use_container_width=True)
                
                # Store results in session state
                st.session_state.evaluation_results = evaluation_results
                
            except Exception as e:
                st.error(f"❌ Error training models: {e}")
                import traceback
                st.exception(traceback)


def model_evaluation():
    """Model Evaluation section."""
    st.title("📊 Model Evaluation")
    st.markdown("Evaluate trained models with comprehensive metrics and visualizations.")
    
    if not st.session_state.get('trained_models') or st.session_state.trained_models is None:
        st.warning("⚠️ No trained models found. Please train models first from the Model Training page.")
        return
    
    evaluation_results = st.session_state.evaluation_results
    if evaluation_results is None:
        st.warning("⚠️ No evaluation results available. Please train models first.")
        return
    
    # Model selection
    st.subheader("Select Model for Detailed Evaluation")
    model_options = list(evaluation_results.keys())
    selected_model = st.radio("Choose model:", model_options, format_func=lambda x: x.replace('_', ' ').title())
    
    if selected_model:
        results = evaluation_results[selected_model]
        pipeline = st.session_state.trained_models[selected_model]
        
        # Get test data from the training session
        # We need to reconstruct or store test data
        # For now, let's use the evaluation results directly
        
        st.subheader("📈 Evaluation Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", f"{results['accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{results['precision']:.4f}")
        with col3:
            st.metric("Recall", f"{results['recall']:.4f}")
        with col4:
            st.metric("F1-Score", f"{results['f1_score']:.4f}")
        
        # Classification Report
        st.subheader("📋 Classification Report")
        y_test = results.get('y_test', None)
        y_pred = results['predictions']
        if y_test is not None:
            report_text = generate_classification_report_text(
                y_test, y_pred
            )
        else:
            report_text = "Classification report unavailable (test labels not stored)."
        st.text(report_text)
        
        # Confusion Matrix
        st.subheader("🔢 Confusion Matrix")
        cm = results['confusion_matrix']
        label_names = ['Negative', 'Positive']
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=label_names,
            y=label_names,
            colorscale='Blues',
            showscale=True,
            text=cm,
            texttemplate="%{z}"
        ))
        fig.update_layout(
            title=f'{selected_model.replace("_", " ").title()} - Confusion Matrix',
            xaxis_title='Predicted Label',
            yaxis_title='True Label'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Probability distribution (if available)
        if results['probabilities'] is not None:
            st.subheader("🎯 Prediction Probabilities")
            
            prob_df = pd.DataFrame({
                'Negative': results['probabilities'][:, 0] if results['probabilities'].ndim > 1 else [results['probabilities'][0]],
                'Positive': results['probabilities'][:, 1] if results['probabilities'].ndim > 1 else [results['probabilities'][1]]
            })
            
            fig = px.histogram(prob_df, title='Prediction Probability Distribution',
                              labels={'value': 'Probability', 'variable': 'Sentiment'},
                              color_discrete_map={'Negative': '#e74c3c', 'Positive': '#2ecc71'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        st.subheader("🔤 Top Features (Words)")
        try:
            feature_importance = get_feature_importance(pipeline, top_n=15)
            if feature_importance:
                words, importances = zip(*[(word, coef) for word, coef in feature_importance[:15]])
                
                # For logistic regression, coefficients can be negative or positive
                # We'll show absolute importance
                fig = go.Figure(go.Bar(
                    x=list(importances),
                    y=list(words),
                    orientation='h',
                    marker_color='#3498db'
                ))
                fig.update_layout(
                    title='Top 15 Important Words',
                    xaxis_title='Coefficient Magnitude',
                    yaxis_title='Words'
                )
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info("Feature importance display unavailable")


def sentiment_prediction():
    """Sentiment Prediction section."""
    st.title("🔍 Sentiment Prediction")
    st.markdown("Predict sentiment for product reviews using the trained model.")
    
    if st.session_state.get('model_pipeline') is None:
        st.warning("⚠️ No trained model available. Please train a model first from the Model Training page.")
        return
    
    # Initialize predictor
    predictor = SentimentPredictor("models/sentiment_model.pkl")
    
    # Single review prediction
    st.subheader("Single Review Prediction")
    review_input = st.text_area(
        "Enter a product review:",
        placeholder="Type or paste a product review here...",
        height=100
    )
    
    col_col1, col_col2 = st.columns([1, 1])
    
    with col_col1:
        if st.button("🔓 Analyze Review", type="primary", use_container_width=True):
            if review_input.strip():
                with st.spinner("Analyzing..."):
                    result = predictor.predict_with_cleaning(review_input)
                
                # Display result
                sentiment = result['sentiment']
                confidence = result['confidence']
                
                # Color based on sentiment
                if sentiment == 'Positive':
                    color = "#2ecc71"  # Green
                    icon = "🟢"
                else:
                    color = "#e74c3c"  # Red
                    icon = "🔴"
                
                st.markdown(f"""
                <div style='padding: 2rem; border-radius: 10px; 
                            background: {'#f0f8f0' if sentiment == 'Positive' else '#fdf2f2'};
                            border: 3px solid {color}; margin: 1rem 0;
                            text-align: center'>
                    <h2 style='color: {color}; margin: 0; {icon}'> {sentiment}</h2>
                    <p style='font-size: 1.2rem; margin: 0.5rem 0;'>Confidence: {confidence:.2%}</p>
                    <p style='font-size: 0.9rem; color: #666; margin: 0.5rem 0;'>
                       Original: "{review_input[:80]}{'...' if len(review_input) > 80 else ''}"
                    </p>
                    <p style='font-size: 0.8rem; color: #666;'>
                       Cleaned: "{result['cleaned_text'][:80]}{'...' if len(result['cleaned_text']) > 80 else ''}"
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # Save to history
                prediction_entry = {
                    'review': review_input,
                    'sentiment': sentiment,
                    'confidence': confidence,
                    'timestamp': 'current session'
                }
                st.session_state.predictions_history.append(prediction_entry)
            else:
                st.warning("⚠️ Please enter a review text.")
    
    with col_col2:
        if st.button("🗑️ Clear Input", use_container_width=True):
            st.rerun()
    
    # Multiple review prediction
    st.subheader("📦 Batch Prediction")
    st.markdown("Enter multiple reviews (one per line):")
    batch_input = st.text_area(
        "Batch reviews:",
        height=150,
        placeholder="Review 1...\nReview 2...\nReview 3..."
    )
    
    if st.button("🔓 Batch Analyze", type="secondary", use_container_width=True):
        if batch_input.strip():
            reviews = [r.strip() for r in batch_input.split('\n') if r.strip()]
            
            with st.spinner("Batch analyzing..."):
                results = predictor.predict_multiple(reviews)
            
            # Display results
            st.success(f"✅ Analyzed {len(results)} reviews")
            
            for i, result in enumerate(results):
                sentiment = result['sentiment']
                confidence = result['confidence']
                
                if sentiment == 'Positive':
                    color = "#2ecc71"
                else:
                    color = "#e74c3c"
                
                with st.expander(f"Review {i+1}: {sentiment} ({confidence:.1%})"):
                    st.write(f"**Original:** {reviews[i][:100]}{'...' if len(reviews[i]) > 100 else ''}")
                    st.write(f"**Cleaned:** {result.get('cleaned_text', 'N/A')[:100]}{'...' if len(result.get('cleaned_text', '')) > 100 else ''}")
                    st.write(f"**Sentiment:** {sentiment} (Confidence: {confidence:.2%})")
                    
                    # Add to history
                    st.session_state.predictions_history.append({
                        'review': reviews[i],
                        'sentiment': sentiment,
                        'confidence': confidence
                    })
        else:
            st.warning("⚠️ Please enter at least one review.")
    
    # Prediction history
    st.subheader("📝 Prediction History")
    if st.session_state.predictions_history:
        history_df = pd.DataFrame(st.session_state.predictions_history)
        st.dataframe(history_df[['review', 'sentiment', 'confidence']].tail(10), use_container_width=True)
    else:
        st.info("No predictions yet in this session.")


def about_project():
    """About Project section."""
    st.title("ℹ️ About Project")
    
    st.markdown("""
    ## Amazon Product Review Sentiment Analysis
    
    **Project Overview:**
    This application performs sentiment analysis on Amazon product reviews using Machine Learning 
    techniques. It classifies customer reviews as either Positive or Negative sentiment based on 
    the review text content.
    
    ## Technology Stack
    - **Python 3**: Core programming language
    - **Pandas**: Data manipulation and analysis
    - **NumPy**: Numerical operations
    - **Scikit-learn**: Machine Learning algorithms and model evaluation
    - **NLTK**: Natural language text processing and preprocessing
    - **Matplotlib & Seaborn**: Static visualizations
    - **Plotly**: Interactive visualizations
    - **Streamlit**: Web application framework
    
    ## ML Workflow
    1. **Data Loading**: CSV dataset upload or sample dataset
    2. **Preprocessing**: Text cleaning (lowercase, HTML removal, special character removal)
    3. **Feature Extraction**: TF-IDF vectorization with unigrams and bigrams
    4. **Model Training**: Logistic Regression and Multinomial Naive Bayes
    5. **Evaluation**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
    6. **Prediction**: Sentiment classification for new reviews
    
    ## Models Trained
    - **Logistic Regression**: Linear model good for text classification
    - **Multinomial Naive Bayes**: Probabilistic classifier for discrete features
    
    ## Evaluation Metrics
    - **Accuracy**: Overall correctness rate
    - **Precision**: Ratio of true positives to predicted positives
    - **Recall**: Ratio of true positives to actual positives
    - **F1-Score**: Harmonic mean of precision and recall
    
    ## Dataset
    - Amazon Reviews Polarity Dataset
    - Contains product reviews with sentiment labels
    - Can upload custom CSV datasets
    
    ## Project Structure
    ```
    amazon-review-sentiment-analysis/
    ├── app.py                  # Main Streamlit application
    ├── requirements.txt        # Python dependencies
    ├── README.md               # Project documentation
    ├── .gitignore              # Git ignore file
    ├── data/
    │   └── sample_reviews.csv  # Sample dataset
    ├── models/
    │   └── sentiment_model.pkl # Trained model
    ├── notebooks/
    │   └── sentiment_analysis.ipynb  # Google Colab notebook
    ├── src/
    │   ├── data_loader.py      # Data loading module
    │   ├── preprocessing.py    # Text preprocessing module
    │   ├── eda.py             # EDA module
    │   ├── train_model.py     # Model training module
    │   ├── evaluate_model.py  # Model evaluation module
    │   └── predict.py         # Prediction module
    └── outputs/
        ├── confusion_matrix.png
        └── model_comparison.png
    ```
    
    ## Installation
    ```bash
    # Install dependencies
    pip install -r requirements.txt
    
    # Run the application
    streamlit run app.py
    ```
    
    ## Contact
    - **Project**: Amazon Product Review Sentiment Analysis
    - **Week**: 3 Internship Project
    - **Status**: Complete and functional
    """)
    
    # Model info if available
    if st.session_state.get('model_pipeline') is not None:
        st.subheader("🤖 Current Model Information")
        try:
            from src.train_model import get_feature_importance
            info = {
                'model_type': type(st.session_state.model_pipeline.named_steps['classifier']).__name__,
                'vectorizer': 'TF-IDF',
                'max_features': 5000,
                'ngram_range': '(1, 2)'
            }
            
            # Try to get vocabulary size
            try:
                tfidf = st.session_state.model_pipeline.named_steps['tfidf']
                info['vocabulary_size'] = len(tfidf.vocabulary_)
            except:
                info['vocabulary_size'] = 'Auto-determined'
            
            # Display info
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Model Type:** {info['model_type']}")
                st.markdown(f"**Vectorizer:** {info['vectorizer']}")
            with col2:
                st.markdown(f"**Max Features:** {info['max_features']}")
                st.markdown(f"**N-Gram Range:** {info['ngram_range']}")
                st.markdown(f"**Vocabulary Size:** {info['vocabulary_size']}")
        except Exception as e:
            st.info("Model info unavailable")


def main():
    """Main application entry point."""
    # Sidebar navigation
    selection = sidebar_navigation()
    
    # Load data section
    load_data_section()
    
    # Route to selected page
    if selection == "🏠 Home Dashboard":
        home_dashboard()
    elif selection == "📁 Dataset Explorer":
        dataset_explorer()
    elif selection == "🧹 Data Preprocessing":
        data_preprocessing()
    elif selection == "📈 Exploratory Data Analysis":
        exploratory_data_analysis()
    elif selection == "🤖 Model Training":
        model_training()
    elif selection == "📊 Model Evaluation":
        model_evaluation()
    elif selection == "🔍 Sentiment Prediction":
        sentiment_prediction()
    elif selection == "ℹ️ About Project":
        about_project()


if __name__ == "__main__":
    main()