import numpy as np
import pandas as pd
import pytest

from futbol.modelos import compute_context, fit_dixon_coles, outcome_1x2_label, predict_dc


def _liga(n_rondas=8, seed=0):
    """Liga sintética: 'Fuerte' marca mucho y recibe poco, 'Debil' al revés."""
    rng = np.random.default_rng(seed)
    teams = ["Fuerte", "Debil", "C", "D", "E", "F"]
    att = {"Fuerte": 0.6, "Debil": -0.5, "C": 0, "D": 0, "E": 0, "F": 0}
    rows, day = [], pd.Timestamp("2025-08-01")
    for _ in range(n_rondas):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                lam = np.exp(0.25 + att[h] - att[a]) * 1.2
                mu = np.exp(att[a] - att[h]) * 1.1
                rows.append(dict(date=day, home=h, away=a, home_goals=rng.poisson(lam), away_goals=rng.poisson(mu),
                                 sot_h=4.0, sot_a=4.0))
                day += pd.Timedelta(days=1)
    return pd.DataFrame(rows)


def test_outcome_label():
    assert outcome_1x2_label(2, 1) == 0
    assert outcome_1x2_label(1, 1) == 1
    assert outcome_1x2_label(0, 3) == 2


def test_dixon_coles_detecta_al_mas_fuerte():
    model = fit_dixon_coles(_liga(), xi=0.0, reg=1.0)
    assert model is not None
    p = predict_dc(model, "Fuerte", "Debil")
    assert p["ph"] + p["pd"] + p["pa"] == pytest.approx(1.0, abs=1e-6)
    assert p["ph"] > 0.6 and p["lam"] > p["mu"]
    q = predict_dc(model, "Debil", "Fuerte")
    assert q["pa"] > q["ph"]


def test_dixon_coles_datos_insuficientes():
    assert fit_dixon_coles(_liga().head(30)) is None


def test_contexto_sin_fuga_de_informacion():
    """Las features de un partido no pueden depender de su propio resultado."""
    df = _liga(n_rondas=2)
    ctx1, _ = compute_context(df)
    df2 = df.copy()
    last = df2.index[-1]
    df2.loc[last, ["home_goals", "away_goals"]] = [9, 0]
    ctx2, _ = compute_context(df2)
    cols = ["elo_diff", "form_h", "form_a"]
    assert np.allclose(ctx1[cols].iloc[-1], ctx2[cols].iloc[-1])
