from src.utils.metrics import metrics
from xgboost import XGBRegressor
from hyperopt import STATUS_OK
import mlflow
from src.data.load_data import X_train, X_test, y_train, y_test

def train(params):
    with mlflow.start_run(nested=True):
        model = XGBRegressor(
            random_state=42,
            **params
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rmse = metrics(y_test, y_pred)

        return {'loss': rmse, 'status': STATUS_OK}