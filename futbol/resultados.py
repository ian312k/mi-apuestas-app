"""Buscar el resultado real de las apuestas pendientes."""

import json

import pandas as pd

from .config import LEAGUES

# ---- Resultados reales de las apuestas pendientes ----
LEAGUE_BY_NAME = {v: k for k, v in LEAGUES.items()}
LEG_LABELS = {"Empate": "D", "Over 2.5 Goles": "O25", "BTTS (Ambos anotan)": "BTTS"}


def parse_legs(bet):
    """Selecciones de una apuesta. Las nuevas las traen en 'Legs'; para las simples antiguas se deducen
    de Liga + Partido ('Local vs Visita') + Pick. Devuelve [] si no se puede saber."""
    raw = bet.get("Legs")
    if isinstance(raw, str) and raw.strip():
        try:
            legs = json.loads(raw)
            return [l for l in legs if l.get("code") in LEAGUES and l.get("home") and l.get("away") and l.get("key")]
        except Exception:
            return []
    if bet.get("Tipo") != "Simple":
        return []
    code = LEAGUE_BY_NAME.get(str(bet.get("Liga")))
    parts = str(bet.get("Partido", "")).split(" vs ")
    if not code or len(parts) != 2:
        return []
    home, away = parts
    pick = str(bet.get("Pick", ""))
    key = {f"Gana {home}": "H", f"Gana {away}": "A"}.get(pick) or LEG_LABELS.get(pick)
    return [{"code": code, "home": home, "away": away, "key": key, "date": None}] if key else []


def leg_won(key, hg, ag):
    return {"H": hg > ag, "D": hg == ag, "A": hg < ag, "O25": hg + ag > 2, "BTTS": hg > 0 and ag > 0}[key]


def find_result(leg, since, load_df):
    """Primer partido jugado home vs away desde la fecha del partido (o de la apuesta). (hg, ag) o None.
    load_df(code) devuelve el histórico de la liga."""
    df = load_df(leg["code"])
    if df.empty:
        return None
    m = df[(df["home"] == leg["home"]) & (df["away"] == leg["away"])]
    if leg.get("date"):
        d = pd.Timestamp(leg["date"]).normalize()
        m = m[(m["date"] >= d - pd.Timedelta(days=1)) & (m["date"] <= d + pd.Timedelta(days=3))]
    else:
        m = m[m["date"] >= since - pd.Timedelta(days=1)]
    if m.empty:
        return None
    r = m.sort_values("date").iloc[0]
    return int(r["home_goals"]), int(r["away_goals"])


def pending_resolutions(db, load_df):
    """Apuestas 'Pendiente' cuyo resultado ya está en los datos históricos, con el estado que les corresponde."""
    out = []
    for bet in db[db["Estado"] == "Pendiente"].to_dict("records"):
        legs = parse_legs(bet)
        if not legs:
            continue
        since = pd.to_datetime(bet.get("Fecha"), errors="coerce")
        since = since if pd.notna(since) else pd.Timestamp("1900-01-01")
        txt, lost, unknown = [], False, False
        for leg in legs:
            res = find_result(leg, since, load_df)
            if res is None:
                unknown = True
                txt.append(f"{leg['home']} ? {leg['away']}")
                continue
            hg, ag = res
            ok = leg_won(leg["key"], hg, ag)
            lost |= not ok
            txt.append(f"{'✅' if ok else '❌'} {leg['home']} {hg}-{ag} {leg['away']}")
        if not lost and unknown:
            continue  # aún faltan partidos por jugarse
        estado = "Perdida" if lost else "Ganada"
        stake, odd = float(bet.get("Stake") or 0), float(bet.get("Cuota") or 1)
        out.append({"ID": bet["ID"], "Fecha": bet["Fecha"], "Partido": bet["Partido"], "Pick": bet["Pick"], "Cuota": odd,
                    "Stake": stake, "Resultado": " · ".join(txt), "Estado": estado,
                    "Ganancia": stake * (odd - 1) if estado == "Ganada" else -stake})
    return pd.DataFrame(out)
