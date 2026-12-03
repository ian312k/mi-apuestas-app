"""Base de datos SQLite de apuestas y ajustes."""

import os
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from .config import DB_FILE, LEGACY_CSV

# ======================================================
# 8. BASE DE DATOS DE APUESTAS (SQLite) + migración desde el CSV anterior
# ======================================================
BET_COLS = ["ID", "Fecha", "Tipo", "Liga", "Partido", "Pick", "Cuota", "Stake", "Prob", "EV", "Estado", "Ganancia", "Cuota_Cierre",
            "Legs"]
# Legs: JSON con las selecciones [{code, home, away, key, date}] para poder buscar el resultado real del partido.


def _db():
    return closing(sqlite3.connect(DB_FILE))


def _normalize_bets_df(df):
    df = df.copy()
    text_cols = ["ID", "Fecha", "Tipo", "Liga", "Partido", "Pick", "Estado", "Legs"]
    for c in BET_COLS:
        if c not in df.columns:
            df[c] = pd.Series([None] * len(df), index=df.index, dtype=object) if c in text_cols else np.nan
    for c in text_cols:
        df[c] = df[c].astype(object)
    legacy = df["Tipo"].isna() & df["Liga"].isin(["Simple", "Parlay"])
    df.loc[legacy, "Tipo"] = df.loc[legacy, "Liga"]
    df.loc[legacy, "Liga"] = "—"
    df["Tipo"] = df["Tipo"].fillna("Simple")
    ev_missing = df["EV"].isna() & df["Prob"].notna() & df["Cuota"].notna()
    df.loc[ev_missing, "EV"] = df.loc[ev_missing, "Prob"] * df.loc[ev_missing, "Cuota"] - 1
    df["ID"] = df["ID"].astype(str)
    df["Ganancia"] = pd.to_numeric(df["Ganancia"], errors="coerce").fillna(0.0)
    df["Estado"] = df["Estado"].fillna("Pendiente")
    return df[BET_COLS]


def _insert_rows(con, df):
    con.executemany(
        f"INSERT OR IGNORE INTO bets ({','.join(BET_COLS)}) VALUES ({','.join('?' * len(BET_COLS))})",
        [tuple(None if (isinstance(v, float) and np.isnan(v)) else v for v in row) for row in df.itertuples(index=False, name=None)],
    )


def init_db():
    with _db() as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS bets (ID TEXT PRIMARY KEY, Fecha TEXT, Tipo TEXT, Liga TEXT, Partido TEXT, "
            "Pick TEXT, Cuota REAL, Stake REAL, Prob REAL, EV REAL, Estado TEXT, Ganancia REAL, Cuota_Cierre REAL)"
        )
        cols = {r[1] for r in con.execute("PRAGMA table_info(bets)")}
        if "Legs" not in cols:  # BD creada con una versión anterior
            con.execute("ALTER TABLE bets ADD COLUMN Legs TEXT")
        con.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
        empty = con.execute("SELECT COUNT(*) FROM bets").fetchone()[0] == 0
        if empty and os.path.exists(LEGACY_CSV):
            try:
                _insert_rows(con, _normalize_bets_df(pd.read_csv(LEGACY_CSV)))
            except Exception:
                pass
        con.commit()


def load_bets():
    with _db() as con:
        out = pd.read_sql_query("SELECT * FROM bets ORDER BY ID DESC", con)[BET_COLS]
    for c in ("Cuota", "Stake", "Prob", "EV", "Ganancia", "Cuota_Cierre"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def save_bet(rec):
    with _db() as con:
        _insert_rows(con, _normalize_bets_df(pd.DataFrame([rec])))
        con.commit()


def import_bets_df(df):
    with _db() as con:
        _insert_rows(con, _normalize_bets_df(df))
        con.commit()


def update_bet_status(bet_id, status):
    """Cambia el estado y recalcula la ganancia. Devuelve cuánto cambia la ganancia (para ajustar el banco)."""
    with _db() as con:
        row = con.execute("SELECT Stake, Cuota, Ganancia FROM bets WHERE ID=?", (str(bet_id),)).fetchone()
        if row is None:
            return 0.0
        stake = float(row[0]) if row[0] is not None else 0.0
        odd = float(row[1]) if row[1] is not None else 1.0
        old = float(row[2]) if row[2] is not None else 0.0
        profit = stake * (odd - 1) if status == "Ganada" else (-stake if status == "Perdida" else 0.0)
        con.execute("UPDATE bets SET Estado=?, Ganancia=? WHERE ID=?", (status, profit, str(bet_id)))
        con.commit()
    return profit - old


def update_bet_closing(bet_id, closing_odd):
    with _db() as con:
        con.execute("UPDATE bets SET Cuota_Cierre=? WHERE ID=?", (float(closing_odd), str(bet_id)))
        con.commit()


def delete_bet(bet_id):
    """Borra la apuesta. Devuelve cuánto cambia la ganancia acumulada (para ajustar el banco)."""
    with _db() as con:
        row = con.execute("SELECT Ganancia FROM bets WHERE ID=?", (str(bet_id),)).fetchone()
        con.execute("DELETE FROM bets WHERE ID=?", (str(bet_id),))
        con.commit()
    return -float(row[0]) if row and row[0] is not None else 0.0


def get_setting(key, default):
    with _db() as con:
        row = con.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def set_setting(key, value):
    with _db() as con:
        con.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, str(value)))
        con.commit()
