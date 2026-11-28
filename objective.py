from benchopt import BaseObjective

from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ShuffleSplit


class Objective(BaseObjective):
    """Predict the sale price of homes, tested on the same held-out homes."""

    name = "House prices"

    url = "https://github.com/benchopt/benchmark_house_prices"

    # Every method trains on the same homes and is tested on the same
    # held-out homes, drawn once per random state.
    parameters = {
        "test_size": [0.25],
        "random_state": [0],
    }

    requirements = ["scikit-learn"]

    min_benchopt_version = "1.8"

    # Each method is fitted once, there is no convergence curve.
    sampling_strategy = "run_once"

    def set_data(self, X, y):
        self.X, self.y = X, y
        self.cv = ShuffleSplit(
            n_splits=1, test_size=self.test_size,
            random_state=self.random_state,
        )

    def split(self, cv_fold, X, y):
        # The homes are pandas objects, split them by position.
        train, test = cv_fold
        return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]

    def get_objective(self):
        self.X_train, self.X_test, self.y_train, self.y_test = self.get_split(
            self.X, self.y
        )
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
