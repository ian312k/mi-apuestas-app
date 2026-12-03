"""Descarga del histórico de football-data.co.uk con respaldo en copia local."""

import io
import os
from datetime import datetime

import numpy as np
import pandas as pd
import requests

from .config import CACHE_DIR, N_SEASONS, UA

# ======================================================
# 3. DATOS (football-data.co.uk) con respaldo local
# ======================================================
def _season_codes(n):
    today = datetime.now()
    start = today.year if today.month >= 7 else today.year - 1
    return [f"{(start - i) % 100:02d}{(start - i + 1) % 100:02d}" for i in range(n)]


def _pick_odds(raw):
    """Cuota de referencia: promedio de mercado > Pinnacle > Bet365 (todas pre-partido)."""
    out = pd.DataFrame(np.nan, index=raw.index, columns=["odd_h", "odd_d", "odd_a"])
    for trip in (("AvgH", "AvgD", "AvgA"), ("PSH", "PSD", "PSA"), ("B365H", "B365D", "B365A")):
        if all(c in raw.columns for c in trip):
            cand = raw[list(trip)].apply(pd.to_numeric, errors="coerce")
            cand.columns = ["odd_h", "odd_d", "odd_a"]
            ok = (cand > 1.01).all(axis=1)
            fill = out["odd_h"].isna() & ok
            if fill.any():
                out.loc[fill, ["odd_h", "odd_d", "odd_a"]] = cand.loc[fill].to_numpy()
    return out


def _clean_season(raw, season):
    tmp = pd.DataFrame({
        "date": pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce"),
        "home": raw["HomeTeam"].astype(str).str.strip(),
        "away": raw["AwayTeam"].astype(str).str.strip(),
        "home_goals": pd.to_numeric(raw["FTHG"], errors="coerce"),
        "away_goals": pd.to_numeric(raw["FTAG"], errors="coerce"),
    })
    for new, old in (("sot_h", "HST"), ("sot_a", "AST")):
        tmp[new] = pd.to_numeric(raw[old], errors="coerce") if old in raw.columns else np.nan
    tmp = pd.concat([tmp, _pick_odds(raw)], axis=1)
    tmp = tmp.dropna(subset=["date", "home_goals", "away_goals"])
    tmp = tmp[(tmp["home"] != "nan") & (tmp["away"] != "nan")]
    tmp["season"] = season
    return tmp


def load_league_data(league_code, n_seasons=N_SEASONS):
    """Descarga las últimas temporadas. Si falla una descarga usa la copia local."""
    frames, msgs = [], []
    os.makedirs(CACHE_DIR, exist_ok=True)
    for s in _season_codes(n_seasons):
        url = f"https://www.football-data.co.uk/mmz4281/{s}/{league_code}.csv"
        path = os.path.join(CACHE_DIR, f"{league_code}_{s}.csv")
        raw = None
        try:
            r = requests.get(url, headers=UA, timeout=25)
            r.raise_for_status()
            raw = pd.read_csv(io.BytesIO(r.content), encoding="latin1", on_bad_lines="skip")
            raw.to_csv(path, index=False)
        except Exception as e:
            msgs.append(f"{league_code} {s}: descarga fallida ({type(e).__name__})")
            if os.path.exists(path):
                try:
                    raw = pd.read_csv(path)
                    msgs.append(f"{league_code} {s}: usando copia local")
                except Exception:
                    raw = None
        if raw is None or raw.empty:
            continue
        try:
            frames.append(_clean_season(raw, s))
        except Exception as e:
            msgs.append(f"{league_code} {s}: formato inesperado ({e})")
    if not frames:
        return pd.DataFrame(), msgs
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["date", "home", "away"]).sort_values("date").reset_index(drop=True)
    return df, msgs
