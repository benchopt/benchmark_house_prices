from benchopt import BaseDataset

import numpy as np
import pandas as pd


class Dataset(BaseDataset):
    """Synthetic homes with the same columns as the real datasets."""

    name = "Simulated"

    parameters = {
        "n_samples": [1000],
        "random_state": [27],
    }

    requirements = ["pandas"]

    test_config = {"n_samples": 200}

    def get_data(self):
        rng = np.random.default_rng(self.random_state)
        n = self.n_samples
        floor_area = rng.uniform(50, 250, n)
        bedrooms = rng.integers(1, 6, n)
        location = rng.choice(["north", "center", "south"], n)
        premium = pd.Series(location).map(
            {"north": 1.2, "center": 1.5, "south": 1.0}
        ).to_numpy()
        price = 1500 * floor_area * premium + 5000 * bedrooms
        price += rng.normal(0, 20000, n)
        X = pd.DataFrame(dict(
            floor_area=floor_area, location=location, bedrooms=bedrooms
        ))
        return dict(X=X, y=pd.Series(price, name="price"))
