from benchopt import BaseSolver

from sklearn.pipeline import make_pipeline
from tabicl import TabICLRegressor

from benchmark_utils.preprocessing import ordinal


class Solver(BaseSolver):
    """TabICL, a tabular foundation model that predicts in context."""

    name = "TabICL"

    parameters = {
        "n_estimators": [8],
    }

    requirements = ["pip::tabicl"]

    test_config = {"n_estimators": 1}

    def set_objective(self, X_train, y_train):
        self.X_train, self.y_train = X_train, y_train
        self.model = make_pipeline(
            ordinal(), TabICLRegressor(n_estimators=self.n_estimators)
        )

    def run(self, _):
        self.model.fit(self.X_train, self.y_train)

    def get_result(self):
        return dict(model=self.model)
