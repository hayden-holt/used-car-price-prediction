from math import sqrt
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import sklearn as sk
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder




def main():
    csv_path = Path(__file__).resolve().parent / "data" / "bmw.csv"
    bmwdf = pd.read_csv(csv_path)
    print("BMW DataFrame Starting Info:")
    recordData(bmwdf)
    print("\nCleaning BMW DataFrame...")
    cleaning(bmwdf)
    print("BMW DataFrame After Cleaning Info:")
    recordData(bmwdf)
    print("\nPreparing Data for Modeling...")
    preModelAccuracyCheck(bmwdf)
    x_train, y_train, x_test, y_test = dataPrep(bmwdf)
    print("\nlinear Regression Model Results:")
    linearRegressionModel(x_train, y_train, x_test, y_test)
    print("\nRandom Forest Model Results:")
    randomForestModel(x_train, y_train, x_test, y_test)
    pass

def recordData(bmwdf):
   rows, columns = bmwdf.shape
   duplicates = bmwdf.duplicated().sum()
   print("Number of rows:", rows)
   print("Number of columns:", columns)
   print("Number of duplicates:", duplicates)
   price_mean = bmwdf["price"].mean()
   price_quartiles = bmwdf["price"].quantile([0.25, 0.5, 0.75])
   print("Mean price:", price_mean)
   print("Quartiles:", price_quartiles.tolist())
   correlation = bmwdf["mileage"].corr(bmwdf["price"])
   print("Correlation between mileage and price:", correlation)



def cleaning(bmwdf):


    # Drop duplicates 
    bmwdf.drop_duplicates(inplace=True)
    print("Duplicates dropped.")

    # Fill missing values if necessary (example: fill with mean for numerical columns)
    for column in bmwdf.select_dtypes(include=['float64', 'int64']).columns:
        bmwdf[column] = bmwdf[column].fillna(bmwdf[column].mean())
    
    print("Missing values filled with mean for numerical columns.")


    #Remove any crazy prices (e.g., prices that are negative or extremely high)
    bmwdf.drop(bmwdf[(bmwdf["price"] < 0) | (bmwdf["price"] >= 100000)].index, inplace=True)

    # loop through all brands/models, find the mean price for each group,
    # and remove any prices that are more than 3 standard deviations from that group mean
    group_mean = bmwdf.groupby(["model", "year"])["price"].transform("mean")
    group_std = bmwdf.groupby(["model", "year"])["price"].transform("std").fillna(0)
    outlier_mask = (bmwdf["price"] - group_mean).abs() > 3 * group_std
    if outlier_mask.any():
        print(f"Removing {outlier_mask.sum()} outlier prices by model and year.")
        bmwdf.drop(bmwdf[outlier_mask].index, inplace=True)

    #Remove any crazy mileage (e.g., mileage that is negative or extremely high)
    bmwdf.drop(bmwdf[(bmwdf["mileage"] < 0) | (bmwdf["mileage"] > 300000)].index, inplace=True)

    #Remove incorrect engine size (Petrol/Diesel cars with engine size = 0)
    mask = (bmwdf["engineSize"] == 0) & ((bmwdf["fuelType"] == "Petrol") | (bmwdf["fuelType"] == "Diesel"))
    bmwdf.drop(bmwdf[mask].index, inplace=True)


def preModelAccuracyCheck(bmwdf):
    plt.hist(bmwdf["price"], bins=30)
    plt.xlabel("Price")
    plt.ylabel("Frequency")
    plt.title("Distribution of Car Prices")
    plt.figure()
    
    plt.boxplot(bmwdf["price"])
    plt.title("Boxplot of Car Prices")
    plt.ylabel("Price")
    plt.figure()
    
    plt.scatter(bmwdf["mileage"], bmwdf["price"])
    plt.xlabel("Mileage")
    plt.ylabel("Price")
    plt.title("Scatter Plot of Mileage vs. Price")
    plt.figure()

    plt.bar(bmwdf["model"].value_counts().index, bmwdf["model"].value_counts().values)
    plt.xlabel("Model")
    plt.ylabel("Count")
    plt.title("Count of Cars by Model")
    plt.xticks(rotation=45)
    plt.figure()
    
def dataPrep(bmwdf):
    x = bmwdf[["mileage", "year", "engineSize","model","fuelType", "transmission",  "tax", "mpg"]]
    y = bmwdf["price"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    print("verifying data prep")
    print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)
    encoder = OneHotEncoder(categories="auto", drop=None,handle_unknown="ignore", min_frequency=None, max_categories=None, sparse_output=True)

    transformer = ColumnTransformer(transformers=[("encoder", encoder, ["model", "transmission", "fuelType"])], remainder="passthrough")
    x_train = transformer.fit_transform(x_train)
    x_test = transformer.transform(x_test)


    print(x_train.shape)
    print(x_test.shape)

    return x_train, y_train, x_test, y_test

def linearRegressionModel(x_train, y_train, x_test, y_test):
    model = sk.linear_model.LinearRegression()
    model.fit(x_train, y_train)
    score = model.score(x_test, y_test)

    #TESTING ACCURACY OF MODEL
    print("Linear Regression Model Score:", score)
    MAE = sk.metrics.mean_absolute_error(y_test, model.predict(x_test))
    MSE = sk.metrics.mean_squared_error(y_test, model.predict(x_test))
    RMSE = sqrt(MSE)
    print("Mean Absolute Error:", MAE)
    print("Root Mean Squared Error:", RMSE)

    plt.scatter(y_test, model.predict(x_test))
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Actual vs Predicted Prices (Linear Regression)")
    plt.figure()

def randomForestModel(x_train, y_train, x_test, y_test):
    model = sk.ensemble.RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    score = model.score(x_test, y_test)
    train_score = model.score(x_train, y_train)
    print("Random Forest Model Training Score:", train_score)

    #TESTING ACCURACY OF MODEL
    print("Random Forest Model Score:", score)
    MAE = sk.metrics.mean_absolute_error(y_test, model.predict(x_test))
    MSE = sk.metrics.mean_squared_error(y_test, model.predict(x_test))
    RMSE = sqrt(MSE)
    print("Mean Absolute Error:", MAE)
    print("Root Mean Squared Error:", RMSE)

    plt.scatter(y_test, model.predict(x_test))
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Actual vs Predicted Prices (Random Forest)")
    plt.show()

main()

