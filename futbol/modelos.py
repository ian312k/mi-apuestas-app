"""Contexto pre-partido, Dixon-Coles, modelos ML, evaluación walk-forward y backtest."""

from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from .cuotas import kelly_pct, odds_to_probs

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# ======================================================
# 4. CONTEXTO PRE-PARTIDO (Elo, forma, descanso, tiros a puerta)
# ======================================================
CTX_COLS = ["elo_diff", "form_h", "form_a", "rest_h", "rest_a", "sot_h_pre", "sot_a_pre"]


class Tracker:
    """Estado secuencial por equipo. Las features se leen ANTES de actualizar con el partido,
    por lo que nunca contienen información del propio encuentro."""
    DEF_SOT = 4.2

    def __init__(self, k=20.0, home_adv=60.0, form_n=5, sot_alpha=0.12):
        self.k, self.ha, self.alpha = k, home_adv, sot_alpha
        self.elo, self.last, self.sot = {}, {}, {}
        self.form = defaultdict(lambda: deque(maxlen=form_n))
        self.sot_mean = self.DEF_SOT

    def _form(self, t):
        f = self.form.get(t)
        if not f:
            return 1.35
        w = np.arange(1, len(f) + 1, dtype=float)
        return float(np.dot(w, np.array(f, float)) / w.sum())

    def features(self, home, away, date):
        def rest(t):
            if t not in self.last:
                return 7.0
            return float(np.clip((date - self.last[t]).days, 2, 14))
        eh, ea = self.elo.get(home, 1500.0), self.elo.get(away, 1500.0)
        return np.array([
            eh + self.ha - ea, self._form(home), self._form(away), rest(home), rest(away),
            self.sot.get(home, self.sot_mean), self.sot.get(away, self.sot_mean),
        ], dtype=float)

    def update(self, r):
        h, a, hg, ag = r.home, r.away, r.home_goals, r.away_goals
        eh, ea = self.elo.get(h, 1500.0), self.elo.get(a, 1500.0)
        exp_h = 1.0 / (1.0 + 10 ** (-(eh + self.ha - ea) / 400.0))
        s = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        delta = self.k * (1.0 + np.log1p(abs(hg - ag))) * (s - exp_h)
        self.elo[h], self.elo[a] = eh + delta, ea - delta
        self.form[h].append(3 if hg > ag else (1 if hg == ag else 0))
        self.form[a].append(3 if ag > hg else (1 if hg == ag else 0))
        self.last[h] = self.last[a] = r.date
        for t, v in ((h, r.sot_h), (a, r.sot_a)):
            if pd.notna(v):
                prev = self.sot.get(t)
                self.sot[t] = float(v) if prev is None else self.alpha * float(v) + (1 - self.alpha) * prev
                self.sot_mean = 0.995 * self.sot_mean + 0.005 * float(v)


def compute_context(df):
    """Añade columnas CTX_COLS (pre-partido) y devuelve también el estado final del Tracker."""
    d = df.sort_values("date").reset_index(drop=True)
    tr = Tracker()
    rows = []
    for r in d.itertuples(index=False):
        rows.append(tr.features(r.home, r.away, r.date))
        tr.update(r)
    ctx = np.vstack(rows) if rows else np.zeros((0, len(CTX_COLS)))
    out = d.copy()
    for j, name in enumerate(CTX_COLS):
        out[name] = ctx[:, j]
    return out, tr

# ======================================================
# 5. DIXON-COLES POR MÁXIMA VEROSIMILITUD (ponderado por tiempo + ridge)
# ======================================================
def fit_dixon_coles(df, ref_date=None, xi=0.004, reg=3.0, window_matches=None):
    """Ajusta log(lambda)=mu0+gamma+att[h]+dfn[a], log(mu)=mu0+att[a]+dfn[h] con la corrección
    tau de Dixon-Coles (rho estimado). 'reg' es una penalización ridge sobre att/dfn
    (shrinkage hacia el equipo promedio). Usa solo los partidos de 'df'."""
    d = df.dropna(subset=["date", "home", "away", "home_goals", "away_goals"]).sort_values("date")
    if window_matches is not None and len(d) > window_matches:
        d = d.tail(window_matches)
    if len(d) < 60:
        return None
    ref = pd.Timestamp(ref_date) if ref_date is not None else d["date"].max()
    days = np.clip((ref - d["date"]).dt.days.to_numpy(float), 0, None)
    w = np.exp(-xi * days)

    teams = sorted(set(d["home"]) | set(d["away"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    h = d["home"].map(idx).to_numpy()
    a = d["away"].map(idx).to_numpy()
    x = d["home_goals"].to_numpy(float)
    y = d["away_goals"].to_numpy(float)
    m00, m01 = (x == 0) & (y == 0), (x == 0) & (y == 1)
    m10, m11 = (x == 1) & (y == 0), (x == 1) & (y == 1)

    def nll(p):
        mu0, gam, rho = p[0], p[1], p[2]
        al, be = p[3:3 + n], p[3 + n:]
        e1 = mu0 + gam + al[h] + be[a]
        e2 = mu0 + al[a] + be[h]
        lam, mu = np.exp(e1), np.exp(e2)
        tau = np.ones_like(lam)
        tau[m00] = 1 - lam[m00] * mu[m00] * rho
        tau[m01] = 1 + lam[m01] * rho
        tau[m10] = 1 + mu[m10] * rho
        tau[m11] = 1 - rho
        tau = np.maximum(tau, 1e-6)
        ll = w * (np.log(tau) + x * e1 - lam + y * e2 - mu)
        val = -ll.sum() + reg * (al @ al + be @ be)
        # gradiente analítico
        dt1, dt2, dtr = np.zeros_like(lam), np.zeros_like(lam), np.zeros_like(lam)
        dt1[m00] = -lam[m00] * mu[m00] * rho / tau[m00]
        dt2[m00] = dt1[m00]
        dt1[m01] = lam[m01] * rho / tau[m01]
        dt2[m10] = mu[m10] * rho / tau[m10]
        dtr[m00] = -lam[m00] * mu[m00] / tau[m00]
        dtr[m01] = lam[m01] / tau[m01]
        dtr[m10] = mu[m10] / tau[m10]
        dtr[m11] = -1.0 / tau[m11]
        g1 = w * (x - lam + dt1)
        g2 = w * (y - mu + dt2)
        grad = np.zeros_like(p)
        grad[0] = -(g1.sum() + g2.sum())
        grad[1] = -g1.sum()
        grad[2] = -(w * dtr).sum()
        grad[3:3 + n] = -(np.bincount(h, g1, n) + np.bincount(a, g2, n)) + 2 * reg * al
        grad[3 + n:] = -(np.bincount(a, g1, n) + np.bincount(h, g2, n)) + 2 * reg * be
        return val, grad

    p0 = np.zeros(3 + 2 * n)
    p0[0] = np.log(max(float(np.average((x + y) / 2.0, weights=w)), 0.5))
    p0[1], p0[2] = 0.25, -0.05
    bounds = [(None, None), (None, None), (-0.25, 0.10)] + [(-2.5, 2.5)] * (2 * n)
    res = minimize(nll, p0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    p = res.x
    counts = pd.concat([d["home"], d["away"]]).value_counts()
    return {
        "teams": teams, "idx": idx, "mu0": float(p[0]), "gam": float(p[1]), "rho": float(p[2]),
        "al": p[3:3 + n].copy(), "be": p[3 + n:].copy(), "n": int(len(d)), "ref": ref,
        "team_n": counts.to_dict(), "xi": xi, "reg": reg,
        "avg_h": float(np.average(x, weights=w)), "avg_a": float(np.average(y, weights=w)),
    }


def dc_expected(model, home, away):
    ih, ia = model["idx"].get(home), model["idx"].get(away)
    al_h = model["al"][ih] if ih is not None else 0.0
    be_h = model["be"][ih] if ih is not None else 0.0
    al_a = model["al"][ia] if ia is not None else 0.0
    be_a = model["be"][ia] if ia is not None else 0.0
    lam = float(np.exp(model["mu0"] + model["gam"] + al_h + be_a))
    mu = float(np.exp(model["mu0"] + al_a + be_h))
    return lam, mu


def dc_matrix(lam, mu, rho, max_goals=10):
    g = np.arange(max_goals)
    probs = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    probs[0, 0] *= 1 - lam * mu * rho
    probs[0, 1] *= 1 + lam * rho
    probs[1, 0] *= 1 + mu * rho
    probs[1, 1] *= 1 - rho
    probs = np.maximum(probs, 0.0)
    return probs / probs.sum()


def predict_dc(model, home, away, max_goals=10):
    """Predicción Dixon-Coles. Equipos sin historial se tratan como equipo promedio (known=False)."""
    known = home in model["idx"] and away in model["idx"]
    lam, mu = dc_expected(model, home, away)
    probs = dc_matrix(lam, mu, model["rho"], max_goals)
    g = np.arange(max_goals)
    tot = np.add.outer(g, g)
    order = np.argsort(probs.ravel())[::-1][:3]
    top = []
    for k in order:
        i, j = np.unravel_index(k, probs.shape)
        top.append((f"{i}-{j}", float(probs[i, j])))
    return {
        "lam": lam, "mu": mu,
        "ph": float(np.tril(probs, -1).sum()), "pd": float(np.trace(probs)), "pa": float(np.triu(probs, 1).sum()),
        "po15": float(probs[tot > 1].sum()), "po25": float(probs[tot > 2].sum()),
        "pbtts": float(probs[1:, 1:].sum()), "top": top, "probs": probs, "known": known,
    }


# ======================================================
# 6. FEATURES, DATASET SIN FUGAS (ventana expansiva) Y MODELOS ML
# ======================================================
FEATURE_NAMES = [
    "Mkt H", "Mkt D", "Mkt A", "DC H", "DC D", "DC A", "λ Local", "λ Visita", "Δλ",
    "Elo Δ", "Forma L", "Forma V", "Descanso L", "Descanso V", "SOT L", "SOT V",
]


def outcome_1x2_label(hg, ag):
    return 0 if hg > ag else (1 if hg == ag else 2)


def make_features(mk, dc, ctx):
    return np.array([
        mk[0], mk[1], mk[2], dc["ph"], dc["pd"], dc["pa"], dc["lam"], dc["mu"], dc["lam"] - dc["mu"], *ctx,
    ], dtype=float)


def iter_blocks(dts, start_pos, block_days):
    """Bloques de 'block_days' días: (inicio, i0, i1). La historia de cada bloque son las filas < i0
    (estrictamente anteriores a la fecha de inicio del bloque)."""
    n, pos = len(dts), start_pos
    step = np.timedelta64(block_days, "D")
    while pos < n:
        bs = dts[pos]
        i0 = int(np.searchsorted(dts, bs, side="left"))
        i1 = max(int(np.searchsorted(dts, bs + step, side="left")), pos + 1)
        yield bs, i0, i1
        pos = i1


def build_dataset(df_ctx, xi, reg, league="", min_hist=150, block_days=14, window_matches=1500):
    """Una fila por partido con features 100% pre-partido. Las features de Dixon-Coles de cada
    partido salen de un modelo ajustado SOLO con partidos anteriores al bloque (sin fuga)."""
    d = df_ctx.sort_values("date").reset_index(drop=True)
    if len(d) <= min_hist + 20:
        return pd.DataFrame()
    dts = d["date"].to_numpy()
    recs = []
    for bs, i0, i1 in iter_blocks(dts, min_hist, block_days):
        model = fit_dixon_coles(d.iloc[:i0], ref_date=pd.Timestamp(bs), xi=xi, reg=reg, window_matches=window_matches)
        if model is None:
            continue
        for r in d.iloc[i0:i1].itertuples(index=False):
            if r.home not in model["idx"] or r.away not in model["idx"]:
                continue
            if not (r.odd_h > 1.01 and r.odd_d > 1.01 and r.odd_a > 1.01):
                continue
            mk = odds_to_probs(r.odd_h, r.odd_d, r.odd_a)
            dc = predict_dc(model, r.home, r.away)
            x = make_features(mk, dc, [getattr(r, c) for c in CTX_COLS])
            rec = {
                "date": r.date, "league": league, "home": r.home, "away": r.away,
                "y": outcome_1x2_label(r.home_goals, r.away_goals),
                "odd_h": r.odd_h, "odd_d": r.odd_d, "odd_a": r.odd_a,
            }
            rec.update(dict(zip(FEATURE_NAMES, x)))
            recs.append(rec)
    return pd.DataFrame(recs)


Z_NAMES = ["DC vs mercado L", "DC vs mercado E", "DC vs mercado V", "Elo Δ", "Forma L−V", "Descanso L−V", "SOT L−V"]


class MLModel:
    """kind='offset' (recomendado): multinomial cuyo punto de partida es el propio mercado (log de las
    probabilidades sin margen) más una corrección con ridge sobre señales propias (Dixon-Coles vs mercado,
    Elo, forma, descanso, tiros). Sin evidencia fuerte no se aparta del mercado, lo que evita probabilidades
    'ruidosas' (sobre todo en el empate, que es casi impredecible).
    kind='trees': XGBoost/RandomForest poco profundo + calibración (regresión logística sobre log-probs,
    ajustada en el 20% cronológicamente más reciente)."""

    def __init__(self, kind="offset", seed=42, alpha=0.03):
        self.kind, self.seed, self.alpha = kind, seed, alpha
        self.base = self.cal = None
        self.W = self.b = self.mu = self.sd = None

    # --- corrección sobre el mercado ---
    @staticmethod
    def _z(X):
        X = np.asarray(X, float)
        mk, dc = np.clip(X[:, 0:3], 1e-6, 1.0), np.clip(X[:, 3:6], 1e-6, 1.0)
        return np.column_stack([np.log(dc / mk), X[:, 9], X[:, 10] - X[:, 11], X[:, 12] - X[:, 13], X[:, 14] - X[:, 15]])

    def _fit_offset(self, X, y):
        X = np.asarray(X, float)
        Z = self._z(X)
        self.mu, self.sd = Z.mean(axis=0), Z.std(axis=0) + 1e-9
        Z = (Z - self.mu) / self.sd
        base = np.log(np.clip(X[:, 0:3], 1e-6, 1.0))
        n, d = Z.shape
        Y = np.eye(3)[np.asarray(y, int)]
        lam = self.alpha * n

        def f(p):
            W, b = p[:d * 3].reshape(d, 3), p[d * 3:]
            L = base + b + Z @ W
            L = L - L.max(axis=1, keepdims=True)
            E = np.exp(L)
            P = E / E.sum(axis=1, keepdims=True)
            nll = -np.log(np.clip((P * Y).sum(axis=1), 1e-12, None)).sum() + 0.5 * lam * (W ** 2).sum()
            G = P - Y
            return nll, np.concatenate([(Z.T @ G + lam * W).ravel(), G.sum(axis=0)])

        r = minimize(f, np.zeros(d * 3 + 3), jac=True, method="L-BFGS-B")
        self.W, self.b = r.x[:d * 3].reshape(d, 3), r.x[d * 3:]

    def _predict_offset(self, X):
        X = np.asarray(X, float)
        L = np.log(np.clip(X[:, 0:3], 1e-6, 1.0)) + self.b + ((self._z(X) - self.mu) / self.sd) @ self.W
        L = L - L.max(axis=1, keepdims=True)
        E = np.exp(L)
        return E / E.sum(axis=1, keepdims=True)

    # --- árboles calibrados ---
    def _make_tree(self):
        if HAS_XGB:
            return xgb.XGBClassifier(
                n_estimators=150, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=5, reg_lambda=3.0, objective="multi:softprob", eval_metric="mlogloss",
                tree_method="hist", random_state=self.seed, n_jobs=-1,
            )
        return RandomForestClassifier(n_estimators=400, min_samples_leaf=8, random_state=self.seed, n_jobs=-1)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        if self.kind == "offset":
            self._fit_offset(X, y)
        else:
            split = int(len(X) * 0.8)
            self.base = self._make_tree()
            self.base.fit(X[:split], y[:split])
            if len(np.unique(y[split:])) == 3:
                P = np.clip(self.base.predict_proba(X[split:]), 1e-6, 1.0)
                self.cal = LogisticRegression(C=1.0, max_iter=2000).fit(np.log(P), y[split:])
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        if self.kind == "offset":
            return self._predict_offset(X)
        P = self.base.predict_proba(X)
        if self.cal is not None:
            P = self.cal.predict_proba(np.log(np.clip(P, 1e-6, 1.0)))
        return P

    def explain(self, x):
        """Tabla Feature / Importancia / Valor para un partido (x = vector de FEATURE_NAMES)."""
        x = np.asarray(x, float).reshape(1, -1)
        if self.kind == "offset":
            return pd.DataFrame({"Feature": Z_NAMES, "Importancia": np.abs(self.W).mean(axis=1), "Valor": self._z(x)[0]})
        return pd.DataFrame({"Feature": FEATURE_NAMES, "Importancia": np.asarray(self.base.feature_importances_, float), "Valor": x[0]})

# ======================================================
# 7. EVALUACIÓN WALK-FORWARD, ESTRATEGIA Y AFINACIÓN
# ======================================================
def brier_multiclass(P, y, n_classes=3):
    y_oh = np.eye(n_classes)[y]
    return float(np.mean(np.sum((P - y_oh) ** 2, axis=1) / n_classes))


def _ll(P, y):
    return float(log_loss(y, np.clip(P, 1e-12, 1.0), labels=[0, 1, 2]))


def evaluate_walkforward(ds, kind="offset", n_test=400, min_train=500, retrain_every=30, seed=42):
    """Evalúa ML vs Dixon-Coles vs Mercado sobre los últimos 'n_test' partidos del dataset.
    Las features ya son pre-partido; el ML se reentrena cada 'retrain_every' partidos usando solo
    filas con fecha estrictamente anterior."""
    ds = ds.sort_values("date").reset_index(drop=True)
    if len(ds) < min_train + 30:
        return None
    n_test = int(min(n_test, len(ds) - min_train))
    start = len(ds) - n_test
    X = ds[FEATURE_NAMES].to_numpy(float)
    y = ds["y"].to_numpy(int)
    dts = ds["date"].to_numpy()
    P_ml = np.zeros((n_test, 3))
    filled = np.zeros(n_test, dtype=bool)
    model, s = None, start
    while s < len(ds):
        e = min(s + retrain_every, len(ds))
        tr_end = int(np.searchsorted(dts, dts[s], side="left"))
        if tr_end >= min_train and len(np.unique(y[:tr_end])) == 3:
            model = MLModel(kind, seed).fit(X[:tr_end], y[:tr_end])
        if model is not None:
            P_ml[s - start:e - start] = model.predict_proba(X[s:e])
            filled[s - start:e - start] = True
        s = e
    if not filled.any():
        return None
    P_ml = P_ml[filled]
    P_dc = X[start:, 3:6][filled]
    P_mk = X[start:, 0:3][filled]
    y_t = y[start:][filled]
    meta = ds.iloc[start:][filled].reset_index(drop=True)
    P = {"Mercado": P_mk, "Dixon-Coles": P_dc, "ML": P_ml}
    return {
        "n": int(len(y_t)), "P": P, "y": y_t, "meta": meta,
        "ll": {k: _ll(v, y_t) for k, v in P.items()},
        "brier": {k: brier_multiclass(v, y_t) for k, v in P.items()},
    }


def simulate_strategy(meta, P_model, P_mk, y, w_model, edge_min, odd_max, kelly_frac, cap_pct,
                      allowed=(0, 1, 2), bank0=100.0, seed=0):
    """Simula apostar a la selección con mayor VENTAJA EN PROBABILIDAD (prob. ajustada - 1/cuota) cuando la
    ventaja >= edge_min, la cuota <= odd_max y el resultado está permitido. Devuelve apuestas, resumen con
    IC95% (bootstrap), desglose por tipo de apuesta y curvas de capital (stake plano y Kelly)."""
    odds = meta[["odd_h", "odd_d", "odd_a"]].to_numpy(float)
    P_adj = w_model * np.asarray(P_model) + (1 - w_model) * np.asarray(P_mk)
    P_adj = P_adj / P_adj.sum(axis=1, keepdims=True)
    edge = P_adj - 1.0 / odds
    ok = (odds <= odd_max) & np.isin(np.arange(3), list(allowed) or [0, 1, 2])[None, :]
    score = np.where(ok, edge, -np.inf)
    k = score.argmax(axis=1)
    rows = np.arange(len(k))
    best = score[rows, k]
    sel = np.isfinite(best) & (best > 0) & (best >= edge_min)
    if not sel.any():
        return {"bets": pd.DataFrame(), "n_bets": 0}
    ids = rows[sel]
    odd = odds[ids, k[ids]]
    p = P_adj[ids, k[ids]]
    won = (y[ids] == k[ids])
    profit = np.where(won, odd - 1.0, -1.0)
    bets = pd.DataFrame({
        "Fecha": meta["date"].dt.strftime("%Y-%m-%d").to_numpy()[ids],
        "Partido": (meta["home"] + " vs " + meta["away"]).to_numpy()[ids],
        "Pick": np.array(["Local", "Empate", "Visita"])[k[ids]], "Cuota": odd, "P ajust.": p,
        "Ventaja (pp)": best[sel] * 100, "EV": p * odd - 1.0, "Acierto": won, "P/L (U)": profit,
    })
    n_b = len(bets)
    by_pick = bets.groupby("Pick").agg(Apuestas=("Cuota", "size"), Esperados=("P ajust.", "sum"),
                                       Reales=("Acierto", "sum"), Profit=("P/L (U)", "sum"))
    by_pick = by_pick.reindex(["Local", "Empate", "Visita"]).dropna(how="all")
    by_pick["% apuestas"] = by_pick["Apuestas"] / n_b * 100
    by_pick["Yield %"] = by_pick["Profit"] / by_pick["Apuestas"] * 100
    rng = np.random.default_rng(seed)
    boots = profit[rng.integers(0, n_b, size=(2000, n_b))].mean(axis=1) * 100
    equity = np.cumsum(profit)
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    bank, kelly_curve = bank0, []
    for pi, oi, wi in zip(p, odd, won):
        stake = bank * kelly_pct(pi, oi, kelly_frac, cap_pct, 0.0) / 100.0
        bank += stake * (oi - 1.0) if wi else -stake
        kelly_curve.append(bank)
    return {
        "bets": bets, "n_bets": n_b, "hit": float(won.mean()), "profit": float(profit.sum()), "by_pick": by_pick.reset_index(),
        "yield": float(profit.mean() * 100), "ci": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
        "max_dd": float((equity - peak).min()), "equity": equity, "kelly_curve": np.array(kelly_curve), "bank0": bank0,
    }


def dc_walkforward_logloss(df, xi, reg, n_test=300, min_hist=150, block_days=14, window_matches=1500):
    """LogLoss de Dixon-Coles (y del mercado en las mismas filas) con reajuste por bloques."""
    d = df.sort_values("date").reset_index(drop=True)
    if len(d) < min_hist + 40:
        return None
    dts = d["date"].to_numpy()
    start = max(min_hist, len(d) - n_test)
    P_dc, P_mk, ys = [], [], []
    for bs, i0, i1 in iter_blocks(dts, start, block_days):
        model = fit_dixon_coles(d.iloc[:i0], ref_date=pd.Timestamp(bs), xi=xi, reg=reg, window_matches=window_matches)
        if model is None:
            continue
        for r in d.iloc[i0:i1].itertuples(index=False):
            if r.home not in model["idx"] or r.away not in model["idx"]:
                continue
            if not (r.odd_h > 1.01 and r.odd_d > 1.01 and r.odd_a > 1.01):
                continue
            dc = predict_dc(model, r.home, r.away)
            P_dc.append([dc["ph"], dc["pd"], dc["pa"]])
            P_mk.append(odds_to_probs(r.odd_h, r.odd_d, r.odd_a))
            ys.append(outcome_1x2_label(r.home_goals, r.away_goals))
    if len(ys) < 30:
        return None
    P_dc, P_mk, ys = np.array(P_dc), np.array(P_mk), np.array(ys)
    return {"n": len(ys), "dc": _ll(P_dc, ys), "mk": _ll(P_mk, ys)}
