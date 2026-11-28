from benchopt import BaseDataset

from sklearn.datasets import fetch_openml


class Dataset(BaseDataset):
    """Home sales in Ames, Iowa (De Cock, 2011), with prices in US dollars."""

    name = "Ames"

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
        return dict(X=X, y=df["SalePrice"].astype(float))
