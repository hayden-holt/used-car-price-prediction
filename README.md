# BMW Used Car Price Prediction

A Python machine learning project that predicts the price of used BMWs based on features such as model, year, mileage, fuel type, transmission and engine size.

I built this project to learn more about Pandas, data cleaning, exploratory data analysis and regression models using a real-world dataset.

## Dataset

The data comes from the Kaggle **100,000 UK Used Car Dataset**. For this project I focused specifically on the BMW data.

### Dataset stats

- 10,781 original BMW listings
- 9 original columns
- 117 duplicate rows found
- 10,596 listings after cleaning
- 8 features used for prediction
- 37 features after one-hot encoding
- 8,476 cars used for training
- 2,120 cars used for testing
- 80/20 train-test split

The features used are:

- Model
- Year
- Mileage
- Transmission
- Fuel type
- Road tax
- MPG
- Engine size

The target variable is `price`.

## Data Cleaning

Before training the models I cleaned the dataset by:

- Removing duplicate listings
- Checking for missing values
- Removing clearly invalid price values
- Checking extreme mileage values
- Removing petrol/diesel cars with an engine size of 0
- Investigating price outliers by model and year

## Exploratory Data Analysis

I used Matplotlib and Pandas to look at relationships within the data.

One of the strongest relationships found was between mileage and price:

**Mileage vs Price correlation: -0.610**

This shows that higher mileage generally leads to a lower used-car price.

I also created visualisations for:

- Price distribution
- Price box plots
- Mileage vs price
- Year vs price
- Actual vs predicted prices

## Machine Learning

Categorical features such as model, transmission and fuel type were converted using one-hot encoding.

I first trained a Linear Regression model to use as a baseline.

### Linear Regression

- R²: **0.867**
- Mean Absolute Error: **£2,939**
- Root Mean Squared Error: **£4,175**

I then trained a Random Forest Regressor to better handle the nonlinear relationships in the data.

### Random Forest

- Test R²: **0.959**
- Training R²: **0.994**
- Mean Absolute Error: **£1,506**
- Root Mean Squared Error: **£2,314**

The Random Forest significantly improved the results, reducing the average prediction error by around **£1,433** compared with Linear Regression.

## Technologies

- Python
- Pandas
- Matplotlib
- scikit-learn
- Git / GitHub

## Current Progress

The project currently includes data cleaning, exploratory analysis, feature preprocessing and comparison of Linear Regression and Random Forest models.

Next I plan to experiment with cross-validation and hyperparameter tuning to see if the Random Forest can be improved further.
