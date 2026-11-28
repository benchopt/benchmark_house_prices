from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

NUMERIC = ["floor_area", "bedrooms"]
CATEGORICAL = ["location"]


def one_hot():
    """One column per location, for linear models."""
    return make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("passthrough", NUMERIC),
    )


def ordinal():
    """One integer code per location, for trees and tabular models."""
    return make_column_transformer(
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         CATEGORICAL),
        ("passthrough", NUMERIC),
    )
