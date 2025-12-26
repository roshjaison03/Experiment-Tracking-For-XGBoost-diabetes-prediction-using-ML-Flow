from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import mlflow
import numpy as np

def metrics(y_test, y_pred , params):
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    # Log params & metrics
    mlflow.log_params(params)
    mlflow.log_metrics({
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2_Score": r2
    })
    return mae, mse, rmse, r2