from sklearn.model_selection import train_test_split
import numpy as np 
from sklearn.datasets import load_diabetes
from src.data.df_data import DiabetesData,cvt_to_df

def load_data(test_size=0.2, random_state=42):
    data = load_diabetes()
    df = cvt_to_df(data)
    df = DiabetesData(df)
    df.drop_column("sex")
    X, y = df.data_x_target_y(df.show(),"s6")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return X_train, X_test, y_train, y_test
