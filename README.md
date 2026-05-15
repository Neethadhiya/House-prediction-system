House Price Prediction System
Overview

This project is an end-to-end Machine Learning application that predicts house prices using structured real-estate features. The system uses a Gradient Boosting Regressor model to learn complex relationships between housing attributes and property prices.

The project covers the complete ML workflow including:

Synthetic dataset generation
Data preprocessing
Feature engineering
Model training
Performance evaluation
Data visualization
Features
Predicts house prices using multiple housing attributes
Uses ensemble learning with Gradient Boosting Regression
Performs preprocessing and feature scaling
Generates analytical visualizations
Evaluates model using MAE and R² score
Saves dataset and prediction charts automatically
Technologies Used
Python
NumPy
Pandas
Scikit-learn
Matplotlib
Machine Learning Approach

This project uses:

Supervised Machine Learning

The model learns from labeled training data where:

Input → House features
Output → House price
Regression Modeling

Since the target variable is continuous (price), this is a regression problem.

Ensemble Learning

The project uses Gradient Boosting Regression, which combines multiple decision trees to improve prediction accuracy and reduce errors.

Project Structure
House-prediction-agent/
│
├── prediction.py
├── ca_synthetic_housing.csv
├── ca_house_price.png
├── README.md
└── .gitignore
Dataset Features
Feature	Description
region	Property region
size	House size in square feet
bedrooms	Number of bedrooms
bathrooms	Number of bathrooms
age	Property age
garage	Garage capacity
pool	Pool availability
condition	Property condition rating
dist_coast	Distance from coast
price	Target house price
Model Used
Gradient Boosting Regressor

The model was selected because it:

Handles nonlinear relationships effectively
Provides high prediction accuracy
Works well with structured/tabular datasets
Captures feature interactions automatically
Reduces prediction errors iteratively
Evaluation Metrics

The model performance is evaluated using:

Mean Absolute Error (MAE)

Measures the average prediction error.

R² Score

Measures how well the model explains the variance in house prices.

Visualizations

The project generates:

Actual vs Predicted Price Plot
Average Price by Region
Feature Importance Analysis
Price Distribution Visualization
Error Distribution Histogram
Installation
Clone Repository
git clone <repository-url>
cd House-prediction-agent
Create Virtual Environment
py -m venv env
Activate Environment
Windows PowerShell
.\env\Scripts\Activate.ps1
Install Dependencies

Run Project
python prediction.py
Output

The project generates:

CSV dataset file
Visualization dashboard image
Model evaluation metrics
Future Improvements
Use real-world housing datasets
Add hyperparameter tuning
Deploy as a web application
Integrate advanced ensemble models
Add real-time prediction interface
