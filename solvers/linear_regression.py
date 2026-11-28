from benchopt import BaseSolver

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from benchmark_utils.preprocessing import one_hot


class Solver(BaseSolver):

    name = "Linear regression"

    requirements = ["scikit-learn"]

    def set_objective(self, X_train, y_train):
        self.X_train, self.y_train = X_train, y_train
        self.model = make_pipeline(one_hot(), LinearRegression())

    def run(self, _):
        self.model.fit(self.X_train, self.y_train)

    def get_result(self):
        return dict(model=self.model)
