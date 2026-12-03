"""Constantes: ligas, archivos y traductor de nombres de equipos."""

DB_FILE = "mis_apuestas_pro.db"
LEGACY_CSV = "mis_apuestas_pro.csv"
CACHE_DIR = "data_cache"
N_SEASONS = 4
UA = {"User-Agent": "Mozilla/5.0 (compatible; predictor-futbol/2.0)"}

LEAGUES = {
    "SP1": "🇪🇸 La Liga",
    "E0": "🏴 Premier League",
    "I1": "🇮🇹 Serie A",
    "D1": "🇩🇪 Bundesliga",
    "F1": "🇫🇷 Ligue 1",
    "N1": "🇳🇱 Eredivisie",
    "P1": "🇵🇹 Primeira Liga",
}
API_LEAGUE_MAP = {
    "SP1": "soccer_spain_la_liga",
    "E0": "soccer_epl",
    "I1": "soccer_italy_serie_a",
    "D1": "soccer_germany_bundesliga",
    "F1": "soccer_france_ligue_one",
    "N1": "soccer_netherlands_eredivisie",
    "P1": "soccer_portugal_primeira_liga",
}

# --- TRADUCTOR DE EQUIPOS (API -> CSV histórico) ---
# Los nombres de football-data.co.uk cambian por temporada: si algún equipo no
# empareja, aparecerá en "Equipos sin emparejar" (pestaña Escáner) para que lo
# agregues aquí.
TEAM_MAP = {
    # 🏴 Premier League
    "Manchester City": "Man City", "Manchester United": "Man United",
    "Nottingham Forest": "Nott'm Forest", "Wolverhampton Wanderers": "Wolves",
    "Brighton & Hove Albion": "Brighton", "Brighton and Hove Albion": "Brighton",
    "Leeds United": "Leeds", "West Ham United": "West Ham",
    "Newcastle United": "Newcastle", "Tottenham Hotspur": "Tottenham",
    "Leicester City": "Leicester", "AFC Bournemouth": "Bournemouth",
    "Ipswich Town": "Ipswich", "Luton Town": "Luton",
    # 🇪🇸 La Liga
    "Athletic Club": "Ath Bilbao", "Athletic Bilbao": "Ath Bilbao",
    "Atlético Madrid": "Ath Madrid", "Atletico Madrid": "Ath Madrid",
    "Real Betis": "Betis", "Celta Vigo": "Celta", "RC Celta de Vigo": "Celta",
    "RCD Espanyol": "Espanol", "Espanyol": "Espanol",
    "Real Sociedad": "Sociedad", "Rayo Vallecano": "Vallecano",
    "Deportivo Alavés": "Alaves", "Alavés": "Alaves", "Real Oviedo": "Oviedo",
    "Levante UD": "Levante", "Elche CF": "Elche", "Real Valladolid": "Valladolid",
    "UD Las Palmas": "Las Palmas", "CD Leganés": "Leganes",
    # 🇮🇹 Serie A
    "Internazionale": "Inter", "Inter Milan": "Inter", "AC Milan": "Milan",
    "AS Roma": "Roma", "Hellas Verona": "Verona", "Parma Calcio 1913": "Parma",
    # 🇩🇪 Bundesliga
    "Borussia Dortmund": "Dortmund", "Bayer Leverkusen": "Leverkusen",
    "Eintracht Frankfurt": "Ein Frankfurt", "Borussia Monchengladbach": "M'gladbach",
    "Borussia Mönchengladbach": "M'gladbach", "VfL Wolfsburg": "Wolfsburg",
    "VfB Stuttgart": "Stuttgart", "TSG Hoffenheim": "Hoffenheim",
    "1899 Hoffenheim": "Hoffenheim", "SC Freiburg": "Freiburg",
    "FSV Mainz 05": "Mainz", "FC Augsburg": "Augsburg",
    "1. FC Heidenheim": "Heidenheim", "VfL Bochum": "Bochum",
    "1. FC Köln": "FC Koln", "FC St. Pauli": "St Pauli", "Hamburger SV": "Hamburg",
    "1. FC Union Berlin": "Union Berlin", "SV Werder Bremen": "Werder Bremen",
    # 🇫🇷 Ligue 1
    "Paris Saint Germain": "Paris SG", "Paris Saint-Germain": "Paris SG",
    "Olympique Marseille": "Marseille", "Olympique Lyonnais": "Lyon",
    "AS Monaco": "Monaco", "OGC Nice": "Nice", "RC Lens": "Lens",
    "Stade Rennais": "Rennes", "Stade Brestois 29": "Brest",
    "RC Strasbourg": "Strasbourg", "Stade de Reims": "Reims",
    "Montpellier HSC": "Montpellier", "Le Havre AC": "Le Havre",
    "AJ Auxerre": "Auxerre", "Angers SCO": "Angers",
    "AS Saint-Étienne": "St Etienne", "FC Lorient": "Lorient", "FC Metz": "Metz",
    # 🇳🇱 Eredivisie
    "Ajax Amsterdam": "Ajax", "AFC Ajax": "Ajax", "FC Twente": "Twente",
    "FC Utrecht": "Utrecht", "SC Heerenveen": "Heerenveen", "FC Groningen": "Groningen",
    "PEC Zwolle": "Zwolle", "Fortuna Sittard": "For Sittard",
    "Heracles Almelo": "Heracles", "RKC Waalwijk": "Waalwijk",
    "NEC Nijmegen": "Nijmegen", "Sparta Rotterdam": "Sparta Rotterdam",
    # 🇵🇹 Primeira Liga
    "Sporting CP": "Sp Lisbon", "Sporting Lisbon": "Sp Lisbon",
    "SL Benfica": "Benfica", "FC Porto": "Porto", "Sporting Braga": "Sp Braga",
    "SC Braga": "Sp Braga", "Vitoria Guimaraes": "Guimaraes",
    "Vitória SC": "Guimaraes", "FC Famalicão": "Famalicao",
    "Gil Vicente FC": "Gil Vicente", "FC Arouca": "Arouca",
}
