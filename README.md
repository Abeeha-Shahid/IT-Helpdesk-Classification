
# IT Helpdesk Ticket Classification

## Project Overview
This project uses Natural Language Processing (NLP) and Machine Learning to automatically classify IT helpdesk tickets into eight different categories.

The application allows users to enter a helpdesk ticket and predicts its relevant category.

## Dataset
- Dataset: IT Helpdesk Ticket Classification
- Input column: `Document`
- Target column: `Topic_group`
- Number of categories: 8

## Ticket Categories
1. Hardware
2. Access
3. HR Support
4. Purchase
5. Storage
6. Administrative rights
7. Internal Project
8. Miscellaneous

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## NLP and Machine Learning
The project includes:
- Text preprocessing
- TF-IDF vectorization
- Training and testing data split
- Multiclass text classification
- Naive Bayes
- Logistic Regression
- Model evaluation and comparison

## Application
A Streamlit application is developed to allow users to enter IT helpdesk tickets and receive predicted categories.

## Project Files
- `app.py` – Streamlit application
- `best_model.pkl` – Trained machine learning model
- `tfidf_vectorizer.pkl` – Fitted TF-IDF vectorizer
- `requirements.txt` – Required Python libraries

## How to Run Locally

1. Install the required libraries:

   `pip install -r requirements.txt`

2. Run the application:

   `streamlit run app.py`
