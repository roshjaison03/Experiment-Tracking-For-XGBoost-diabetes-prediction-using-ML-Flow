from src.models.model_info import space
import mlflow
from hyperopt import fmin, tpe, Trials
from src.models.train import train


def trials():
    trials = Trials()

    with mlflow.start_run(run_name="XGBoost_Hyperopt_Optimization"):
        best_params = fmin(
            fn=train,
            space=space,
            algo=tpe.suggest,
            max_evals=50,
            trials=trials
        )

        print("\n🎯 Best parameters found:")
        print(best_params)
        mlflow.log_params(best_params)
