# Game_Winner_Prediction# PUBG Winner Prediction Using Machine Learning

## Project Overview
An end-to-end Machine Learning project that predicts PUBG player placement percentage (`winPlacePerc`) using player performance statistics.

The project uses a Random Forest Regression model and Streamlit to provide an interactive prediction interface.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Random Forest Regression
- Streamlit
- Joblib

## Machine Learning Workflow
1. Data Understanding
2. Exploratory Data Analysis (EDA)
3. Data Preprocessing
4. Feature Engineering and Data Splitting
5. Model Training and Comparison
6. Model Evaluation
7. Model Serialization
8. Streamlit Application Development

## Model Performance

| Metric | Result |
|---|---:|
| R² Score | 0.9162 |
| MAE | 0.0624 |
| RMSE | 0.0891 |

*Reported results from the project's evaluation sample.*

## Application Features
- Interactive PUBG player statistics input
- Match type selection
- Random Forest prediction
- Predicted placement score
- Input validation
- Model performance dashboard

## How to Run

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Objective
To demonstrate an end-to-end Machine Learning workflow, from data exploration and model development to deployment through an interactive Streamlit application.
