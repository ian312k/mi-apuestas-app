import numpy as np
import pytest

from futbol.cuotas import (blend_probs, kelly_pct, odds_to_probs, overround, parse_odds_item, pick_from_probs,
                           prob_edges, safe_fair_odds)

P = dict(odd_max=8.0, edge_min=0.02, kelly_frac=0.25, cap_pct=3.0, allowed=[0, 1, 2])


def test_odds_to_probs_quita_el_margen():
    p = odds_to_probs(2.0, 3.5, 4.0)
    assert p.sum() == pytest.approx(1.0)
    assert p[0] > p[1] > p[2]


def test_cuotas_justas_dan_probabilidades_exactas():
    assert odds_to_probs(2.0, 4.0, 4.0) == pytest.approx([0.5, 0.25, 0.25])


def test_overround():
    assert overround(2.0, 4.0, 4.0) == pytest.approx(0.0)
    assert overround(1.9, 3.8, 3.8) > 0


def test_safe_fair_odds_no_divide_por_cero():
    assert safe_fair_odds(0.5) == pytest.approx(2.0)
    assert np.isfinite(safe_fair_odds(0.0))


def test_blend_probs():
    p = blend_probs([0.6, 0.2, 0.2], [0.4, 0.3, 0.3], 0.5)
    assert p == pytest.approx([0.5, 0.25, 0.25])


def test_kelly_valor_conocido():
    # p=0.5, cuota 2.2 -> Kelly completo = (1.2*0.5 - 0.5)/1.2 = 8.33 %; un cuarto = 2.08 %
    assert kelly_pct(0.5, 2.2, fraction=0.25, cap_pct=10) == pytest.approx(100 * 0.25 * 0.1 / 1.2)


def test_kelly_sin_valor_es_cero():
    assert kelly_pct(0.4, 2.0) == 0.0
    assert kelly_pct(0.5, 2.0) == 0.0


def test_kelly_respeta_el_tope():
    assert kelly_pct(0.9, 3.0, fraction=1.0, cap_pct=3.0) == 3.0


def test_kelly_respeta_la_ventaja_minima():
    # ventaja = 0.5 - 1/2.1 = 2.4 pp
    assert kelly_pct(0.5, 2.1, min_edge=0.03) == 0.0
    assert kelly_pct(0.5, 2.1, min_edge=0.02) > 0.0


def test_prob_edges():
    assert prob_edges([0.5, 0.3, 0.2], [2.5, 4.0, 5.0]) == pytest.approx([0.1, 0.05, 0.0])


def test_pick_elige_la_mayor_ventaja():
    k, ev, kp = pick_from_probs([0.5, 0.3, 0.2], [2.5, 4.0, 5.0], P)
    assert k == 0
    assert ev == pytest.approx(0.25)
    assert 0 < kp <= P["cap_pct"]


def test_pick_sin_ventaja_suficiente():
    assert pick_from_probs([0.41, 0.3, 0.29], [2.5, 3.4, 3.6], P) is None


def test_pick_respeta_cuota_maxima_y_resultados_permitidos():
    adj, odds = [0.15, 0.4, 0.45], [6.0, 3.0, 10.0]   # la visita tiene la mayor ventaja pero cuota > 8
    k, _, _ = pick_from_probs(adj, odds, P)
    assert k == 1
    assert pick_from_probs(adj, odds, {**P, "allowed": [0, 2]}) is None


def _item(books):
    return {"home_team": "A", "away_team": "B", "bookmakers": [
        {"title": t, "markets": [{"key": "h2h", "outcomes": [
            {"name": "A", "price": h}, {"name": "Draw", "price": d}, {"name": "B", "price": a}]}]}
        for t, (h, d, a) in books.items()]}


def test_parse_odds_item_mejor_cuota_y_promedio():
    o = parse_odds_item(_item({"X": (2.0, 3.0, 4.0), "Y": (2.2, 3.2, 3.8)}))
    assert o["best"] == (2.2, 3.2, 4.0)
    assert o["books"] == ("Y", "Y", "X")
    assert o["avg"] == pytest.approx((2.1, 3.1, 3.9))
    assert o["n_books"] == 2


def test_parse_odds_item_incompleto():
    item = _item({"X": (2.0, 3.0, 4.0)})
    item["bookmakers"][0]["markets"][0]["outcomes"].pop(1)   # sin empate
    assert parse_odds_item(item) is None
