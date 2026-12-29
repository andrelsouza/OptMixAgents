"""Input validation shared by both model backends, without running a sampler."""

import pandas as pd
import pytest

from optmix.mmm.models.bayesian_mmm import BayesianMMM
from optmix.mmm.models.ridge_mmm import RidgeMMM


@pytest.mark.parametrize("model", [RidgeMMM, BayesianMMM])
@pytest.mark.parametrize(
    ("missing", "channels", "message"),
    [
        ("rows", None, "empty"),
        ("sales", None, "target.*sales"),
        ("week", None, "date.*week"),
        (None, ["radio", "tv", "print"], "channel.*tv.*print"),
    ],
)
def test_fit_rejects_incomplete_data(model, missing, channels, message):
    data = pd.DataFrame({"week": ["2025-01-01"], "radio": [5], "sales": [10]})
    if missing == "rows":
        data = data.iloc[:0]
    elif missing:
        data = data.drop(columns=[missing])

    with pytest.raises(ValueError, match=message):
        model().fit(data, target="sales", date_col="week", channels=channels)
