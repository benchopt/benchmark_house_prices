from benchopt import BaseDataset

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


class Dataset(BaseDataset):
    """California housing (Pace and Barry, 1997), from the 1990 census.

    Each row is a block group, and the price is its median home value, in
    US dollars.
    """

    name = "California"

    # The seed draws which block groups are held out to test the methods.
    parameters = {
        "test_size": [0.25],
        "seed": [0],
    }

    requirements = ["scikit-learn", "pandas"]

    def get_data(self):
        X, y = fetch_california_housing(as_frame=True, return_X_y=True)
        X_train, X_test, y_train, y_test = train_test_split(
            X, 100_000 * y, test_size=self.test_size, random_state=self.seed,
        )
        return dict(X_train=X_train, X_test=X_test,
                    y_train=y_train, y_test=y_test)
