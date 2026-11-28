from benchopt import BaseSolver

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline

from benchmark_utils.preprocessing import ordinal


class Solver(BaseSolver):

    name = "Random forest"

    parameters = {
        "n_estimators": [300],
    }

    requirements = ["scikit-learn"]

    test_config = {"n_estimators": 10}

    def set_objective(self, X_train, y_train):
        self.X_train, self.y_train = X_train, y_train
        self.model = make_pipeline(
            ordinal(),
            RandomForestRegressor(
                n_estimators=self.n_estimators, random_state=0
            ),
        )

    def run(self, _):
        self.model.fit(self.X_train, self.y_train)

    def get_result(self):
        return dict(model=self.model)
