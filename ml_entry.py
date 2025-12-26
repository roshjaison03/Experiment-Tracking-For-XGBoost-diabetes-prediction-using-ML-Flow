import mlflow
from src.data.load_data import load_data
from src.models.trails import trials
from src.models.train import train
import sys
import os


def main(trials = False,predict = False):
    mlflow.set_experiment("Diabetes_XGBoost_Regression")
    X_train, X_test, y_train, y_test = load_data()
    if trials:
        trials()
    else:
        train(X_train, X_test, y_train, y_test)

if main == "__main__":
    main(trials=True)