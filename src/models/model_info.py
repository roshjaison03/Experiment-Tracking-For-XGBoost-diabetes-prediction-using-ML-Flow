from xgboost import XGBRegressor
from hyperopt import hp

models_info = {
    "xgboost_regressor": {
        "model": XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.8,
            random_state=42
        ),
        "type": "XGBoost Regressor",
        "description": "Gradient boosted trees model for regression with regularization and high performance on small datasets.",
        "params": {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
            "random_state": 42
        }
    }
}
space = {
    'max_depth': hp.choice('max_depth', range(2, 10)),
    'learning_rate': hp.uniform('learning_rate', 0.01, 0.3),
    'n_estimators': hp.choice('n_estimators', range(50, 400)),
    'subsample': hp.uniform('subsample', 0.5, 1.0),
    'colsample_bytree': hp.uniform('colsample_bytree', 0.5, 1.0),
    'gamma': hp.uniform('gamma', 0, 0.5),
    'reg_alpha': hp.uniform('reg_alpha', 0, 1),
    'reg_lambda': hp.uniform('reg_lambda', 0, 2)
}