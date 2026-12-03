import sqlite3

import pytest

import futbol.db as db


@pytest.fixture(autouse=True)
def bd_temporal(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_FILE", str(tmp_path / "test.db"))
    monkeypatch.setattr(db, "LEGACY_CSV", str(tmp_path / "no_existe.csv"))
    db.init_db()


def _bet(id_, cuota=2.5, stake=10):
    return {"ID": id_, "Fecha": "2026-12-01", "Tipo": "Simple", "Liga": "🇪🇸 La Liga", "Partido": "A vs B",
            "Pick": "Gana A", "Cuota": cuota, "Stake": stake, "Prob": 0.45, "Estado": "Pendiente", "Ganancia": 0.0}


def test_guardar_y_cargar():
    db.save_bet(_bet("1"))
    bets = db.load_bets()
    assert len(bets) == 1
    assert bets.iloc[0]["EV"] == pytest.approx(0.45 * 2.5 - 1)


def test_no_duplica_ids():
    db.save_bet(_bet("1"))
    db.save_bet(_bet("1"))
    assert len(db.load_bets()) == 1


def test_estado_devuelve_cambio_de_ganancia():
    db.save_bet(_bet("1"))
    assert db.update_bet_status("1", "Ganada") == pytest.approx(15.0)
    assert db.update_bet_status("1", "Perdida") == pytest.approx(-25.0)
    assert db.update_bet_status("1", "Push") == pytest.approx(10.0)
    assert db.load_bets().iloc[0]["Ganancia"] == 0.0


def test_borrar_devuelve_cambio_de_ganancia():
    db.save_bet(_bet("1"))
    db.update_bet_status("1", "Ganada")
    assert db.delete_bet("1") == pytest.approx(-15.0)
    assert db.load_bets().empty


def test_ajustes():
    assert db.get_setting("bank", "1000") == "1000"
    db.set_setting("bank", 1234.5)
    assert float(db.get_setting("bank", "0")) == 1234.5


def test_migra_bd_antigua_sin_columna_legs(tmp_path, monkeypatch):
    path = str(tmp_path / "vieja.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE bets (ID TEXT PRIMARY KEY, Fecha TEXT, Tipo TEXT, Liga TEXT, Partido TEXT, Pick TEXT, "
                "Cuota REAL, Stake REAL, Prob REAL, EV REAL, Estado TEXT, Ganancia REAL, Cuota_Cierre REAL)")
    con.execute("INSERT INTO bets (ID, Estado, Cuota, Stake) VALUES ('viejo', 'Pendiente', 2.0, 5)")
    con.commit()
    con.close()
    monkeypatch.setattr(db, "DB_FILE", path)
    db.init_db()
    bets = db.load_bets()
    assert "Legs" in bets.columns and bets.iloc[0]["ID"] == "viejo"
