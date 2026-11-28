from benchopt import BaseDataset

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


class Dataset(BaseDataset):
    """Home sales in Ames, Iowa (De Cock, 2011), with prices in US dollars."""

    name = "Ames"

    # The seed draws which homes are held out to test the methods.
    parameters = {
        "test_size": [0.25],
        "seed": [0],
    }

    requirements = ["scikit-learn", "pandas"]

    def get_data(self):
        df = fetch_openml("house_prices", version=1, as_frame=True).frame
        X = df[["GrLivArea", "Neighborhood", "BedroomAbvGr"]].rename(
            columns={
                "GrLivArea": "floor_area",
                "Neighborhood": "location",
                "BedroomAbvGr": "bedrooms",
            }
        )
        X["location"] = X["location"].astype(str)
        X_train, X_test, y_train, y_test = train_test_split(
            X, df["SalePrice"].astype(float),
            test_size=self.test_size, random_state=self.seed,
        )
        return dict(X_train=X_train, X_test=X_test,
                    y_train=y_train, y_test=y_test)
