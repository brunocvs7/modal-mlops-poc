import pandas as pd

from churn_poc.features import build_features


def _df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [20, 0],
            "income": [4000.0, 1000.0],
            "tenure_months": [2, 12],
            "support_tickets": [6, 0],
        }
    )


def test_build_features():
    out = build_features(_df())
    assert out["income_per_age"].tolist() == [200.0, 1000.0]
    assert out["is_new_customer"].tolist() == [1, 0]


def test_tickets_per_month_counts_the_first_month():
    out = build_features(_df())
    assert out["tickets_per_month"].tolist() == [2.0, 0.0]


def test_tickets_per_month_on_day_zero_does_not_divide_by_zero():
    df = _df().assign(tenure_months=[0, 0])
    assert build_features(df)["tickets_per_month"].tolist() == [6.0, 0.0]


def test_build_features_does_not_mutate_input():
    df = _df()
    build_features(df)
    assert list(df.columns) == ["age", "income", "tenure_months", "support_tickets"]
