from benchopt import BaseObjective

from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class Objective(BaseObjective):
    """Predict the sale price of homes, tested on the same held-out homes."""

    name = "House prices"

    url = "https://github.com/benchopt/benchmark_house_prices"

    requirements = ["scikit-learn"]

    min_benchopt_version = "1.8"

    # Each method is fitted once, there is no convergence curve.
    sampling_strategy = "run_once"

    def set_data(self, X_train, X_test, y_train, y_test):
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test

    def get_objective(self):
        # Methods only see the training homes.
        return dict(X_train=self.X_train, y_train=self.y_train)

    def evaluate_result(self, model):
        y_pred = model.predict(self.X_test)
        return dict(
            # Average price error, in the currency of the dataset.
            mae=mean_absolute_error(self.y_test, y_pred),
            rmse=mean_squared_error(self.y_test, y_pred) ** 0.5,
            r2=r2_score(self.y_test, y_pred),
        )

    def get_one_result(self):
        return dict(model=DummyRegressor().fit(self.X_train, self.y_train))
