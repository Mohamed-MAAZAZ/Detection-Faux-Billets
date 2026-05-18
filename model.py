import pandas as pd
import statsmodels.api as sm
from statsmodels.api import Logit


def train_model():
    df = pd.read_csv("billet_complet.csv")

    y = df["is_genuine"]
    X = df[["height_right", "margin_low", "margin_up", "length"]]

    X = sm.add_constant(X)

    model = Logit(y, X).fit(disp=0)

    return model, df


def predict_billet(model, height_right, margin_low, margin_up, length):

    data = pd.DataFrame(
        {
            "const": [1],
            "height_right": [height_right],
            "margin_low": [margin_low],
            "margin_up": [margin_up],
            "length": [length],
        }
    )

    proba = model.predict(data)[0]
    pred = 1 if proba >= 0.5 else 0

    return pred, proba
