from futbol.equipos import match_team

HIST = ["Man City", "Ath Madrid", "Paris SG", "Sociedad", "Bayern Munich", "Alaves"]


def test_traductor_de_nombres():
    assert match_team("Manchester City", HIST) == "Man City"
    assert match_team("Atlético Madrid", HIST) == "Ath Madrid"
    assert match_team("Paris Saint-Germain", HIST) == "Paris SG"


def test_acentos_y_parecidos():
    assert match_team("Alavés", HIST) == "Alaves"
    assert match_team("Bayern München", HIST) == "Bayern Munich"


def test_sin_coincidencia():
    assert match_team("Equipo Inexistente", HIST) is None
    assert match_team("", HIST) is None
