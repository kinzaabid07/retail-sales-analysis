import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
class DemandModel:
    def __init__(self):
        self.model = None
    def train(self, data):
        model_data = data.copy()
        model_data = model_data[
            model_data["Quantity"] > 0
        ]
        if len(model_data) < 20:
            raise ValueError("Not enough records to train model")
        model_data = model_data.sample(
            n=min(15000, len(model_data)),
            random_state=42
        )
        model_data["Month"] = (
            model_data["InvoiceDate"].dt.month
        )
        model_data["Day"] = (
            model_data["InvoiceDate"].dt.day
        )
        model_data["Weekday"] = (
            model_data["InvoiceDate"].dt.dayofweek
        )
        features = [
            "StockCode", "Country", "UnitPrice",
            "Month", "Day", "Weekday"
        ]
        X = model_data[features]
        y = model_data["Quantity"]
        numeric_features = [
            "UnitPrice", "Month", "Day", "Weekday"
        ]
        categorical_features = [
            "StockCode", "Country"
        ]
        preprocessor = ColumnTransformer([
            (
                "numeric",
                StandardScaler(),
                numeric_features
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=10
                ),
                categorical_features
            )
        ])
        self.model = Pipeline([
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=50,
                    max_depth=12,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1
                )
            )
        ])
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42
        )
        self.model.fit(X_train, y_train)
        predictions = self.model.predict(X_test)
        metrics = {
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(
                mean_squared_error(y_test, predictions)
            ),
            "R2 Score": r2_score(y_test, predictions)
        }
        return metrics
    def save(self, path="reports/demand_model.pkl"):
        if self.model is None:
            raise ValueError("Train the model before saving")
        joblib.dump(self.model, path)
        return "Model saved successfully"
