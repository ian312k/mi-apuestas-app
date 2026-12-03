import json

import pandas as pd

from futbol.resultados import leg_won, parse_legs, pending_resolutions

HIST = pd.DataFrame({
    "date": pd.to_datetime(["2026-09-27", "2026-09-27", "2026-12-06"]),
    "home": ["A", "C", "E"], "away": ["B", "D", "F"],
    "home_goals": [2, 1, 0], "away_goals": [0, 1, 0],
})
LOAD = lambda code: HIST  # noqa: E731


def _bet(id_, partido="A vs B", pick="Gana A", legs=None, tipo="Simple", liga="🇪🇸 La Liga"):
    return {"ID": id_, "Fecha": "2026-09-20", "Tipo": tipo, "Liga": liga, "Partido": partido, "Pick": pick,
            "Cuota": 2.0, "Stake": 10.0, "Estado": "Pendiente", "Legs": legs}


def _legs(*legs):
    return json.dumps([dict(code="SP1", home=h, away=a, key=k, date=d) for h, a, k, d in legs])


def test_leg_won():
    assert leg_won("H", 2, 1) and leg_won("D", 1, 1) and leg_won("A", 0, 1)
    assert leg_won("O25", 2, 1) and not leg_won("O25", 1, 1)
    assert leg_won("BTTS", 1, 1) and not leg_won("BTTS", 2, 0)


def test_parse_legs_apuesta_antigua():
    assert parse_legs(_bet("1")) == [{"code": "SP1", "home": "A", "away": "B", "key": "H", "date": None}]
    assert parse_legs(_bet("1", pick="Over 2.5 Goles"))[0]["key"] == "O25"
    assert parse_legs(_bet("1", tipo="Parlay", partido="Combinada (2)")) == []
    assert parse_legs(_bet("1", liga="—")) == []


def test_pendientes_resueltas():
    db = pd.DataFrame([
        _bet("gana"),                                                     # A 2-0 B -> Ganada
        _bet("pierde", partido="C vs D", pick="Gana C"),                 # 1-1 -> Perdida
        _bet("futuro", legs=_legs(("E", "F", "H", "2026-12-20"))),       # aún no jugado
        _bet("combi", tipo="Parlay", legs=_legs(("A", "B", "A", "2026-09-27"), ("X", "Y", "H", "2026-12-20"))),
    ])
    out = pending_resolutions(db, LOAD).set_index("ID")
    assert out.loc["gana", "Estado"] == "Ganada" and out.loc["gana", "Ganancia"] == 10.0
    assert out.loc["pierde", "Estado"] == "Perdida" and out.loc["pierde", "Ganancia"] == -10.0
    assert out.loc["combi", "Estado"] == "Perdida"   # un partido fallado basta
    assert "futuro" not in out.index


def test_ignora_ya_cerradas():
    db = pd.DataFrame([{**_bet("x"), "Estado": "Ganada"}])
    assert pending_resolutions(db, LOAD).empty
