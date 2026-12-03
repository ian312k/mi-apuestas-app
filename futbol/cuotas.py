"""Cálculos con cuotas: probabilidades, margen, ventaja, Kelly y lectura de la API."""

import re

import numpy as np

# ======================================================
# 2. UTILIDADES DE CUOTAS / APUESTAS
# ======================================================
def odds_to_probs(oh, od, oa):
    inv = np.array([1.0 / max(float(oh), 1.01), 1.0 / max(float(od), 1.01), 1.0 / max(float(oa), 1.01)])
    return inv / inv.sum()


def overround(oh, od, oa):
    return 1.0 / max(float(oh), 1.01) + 1.0 / max(float(od), 1.01) + 1.0 / max(float(oa), 1.01) - 1.0


def safe_fair_odds(p, eps=1e-12):
    return 1.0 / float(np.clip(p, eps, 1.0))


def blend_probs(p_model, p_market, w_model):
    """Mezcla modelo/mercado: w_model=0.4 -> 40% modelo, 60% mercado."""
    p = w_model * np.asarray(p_model, float) + (1.0 - w_model) * np.asarray(p_market, float)
    return p / p.sum()


def kelly_pct(prob, odd, fraction=0.25, cap_pct=3.0, min_edge=0.0):
    """% del banco a apostar: Kelly fraccionado con tope por apuesta. 'min_edge' es la ventaja
    mínima en puntos de probabilidad (prob - 1/cuota); con 0 equivale a exigir EV > 0."""
    if prob <= 0 or odd <= 1.0:
        return 0.0
    if prob - 1.0 / odd <= min_edge:
        return 0.0
    b = odd - 1.0
    f = (b * prob - (1.0 - prob)) / b
    return float(min(max(0.0, f * fraction) * 100.0, cap_pct))


def prob_edges(adj, odds):
    """Ventaja en puntos de probabilidad: prob. ajustada - probabilidad implícita de la cuota (1/cuota)."""
    return np.asarray(adj, float) - 1.0 / np.maximum(np.asarray(odds, float), 1.01)


def pick_from_probs(adj, odds, P):
    """Mejor selección 1X2. Se elige y se filtra por VENTAJA EN PROBABILIDAD (no por EV bruto): el EV crece
    con la cuota, así que un umbral de EV favorece sistemáticamente empates y cuotas largas, donde el
    ruido del modelo se amplifica. Devuelve (k, ev, kelly%) o None."""
    adj = np.asarray(adj, float)
    odds = np.asarray(odds, float)
    edge = prob_edges(adj, odds)
    ok = (odds <= P["odd_max"]) & (odds > 1.01) & np.isin(np.arange(3), P.get("allowed") or [0, 1, 2])
    score = np.where(ok, edge, -np.inf)
    k = int(np.argmax(score))
    best = float(score[k])
    if not np.isfinite(best) or best <= 0 or best < P["edge_min"]:
        return None
    return k, float(adj[k] * odds[k] - 1.0), kelly_pct(adj[k], odds[k], P["kelly_frac"], P["cap_pct"], P["edge_min"])


def _scrub(msg, api_key):
    msg = str(msg)
    if api_key:
        msg = msg.replace(api_key, "***")
    return re.sub(r"apiKey=[^&\s)]+", "apiKey=***", msg)


def _to_int(v):
    try:
        return int(float(v))
    except Exception:
        return None


def parse_odds_item(item):
    """Cuota promedio (consenso, para la prob. de mercado) y MEJOR cuota por resultado entre todas las casas."""
    hn, an = item.get("home_team"), item.get("away_team")
    prices = {"H": [], "D": [], "A": []}
    best = {"H": (np.nan, ""), "D": (np.nan, ""), "A": (np.nan, "")}
    for book in item.get("bookmakers") or []:
        for m in book.get("markets") or []:
            if m.get("key") != "h2h":
                continue
            for o in m.get("outcomes") or []:
                pr = o.get("price")
                if pr is None or pr <= 1.01:
                    continue
                nm = o.get("name")
                k = "H" if nm == hn else ("A" if nm == an else "D")
                prices[k].append(float(pr))
                if np.isnan(best[k][0]) or pr > best[k][0]:
                    best[k] = (float(pr), book.get("title", ""))
    if any(len(v) == 0 for v in prices.values()):
        return None
    return {
        "avg": tuple(float(np.mean(prices[k])) for k in "HDA"),
        "best": tuple(best[k][0] for k in "HDA"),
        "books": tuple(best[k][1] for k in "HDA"),
        "n_books": int(max(len(v) for v in prices.values())),
    }
