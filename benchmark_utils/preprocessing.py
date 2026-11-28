from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

# Text columns (such as a neighborhood) are encoded, numbers pass through.
CATEGORICAL = make_column_selector(dtype_include=object)
NUMERIC = make_column_selector(dtype_exclude=object)


def one_hot():
    """One column per category, for linear models."""
    return make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("passthrough", NUMERIC),
    )


def ordinal():
    """One integer code per category, for trees and tabular models."""
    return make_column_transformer(
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         CATEGORICAL),
        ("passthrough", NUMERIC),
    )
