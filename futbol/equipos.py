"""Emparejar nombres de equipos de la API de cuotas con los del histórico."""

import re
import unicodedata
from difflib import get_close_matches

from .config import TEAM_MAP

_STOP_TOKENS = {"fc", "cf", "afc", "ac", "sc", "ud", "rcd", "ca", "cd", "sd", "ssc",
                "as", "us", "vfl", "vfb", "tsg", "fsv", "sv", "bv", "1", "de", "club"}


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(t for t in s.split() if t not in _STOP_TOKENS)


def match_team(api_name, candidates, cutoff=0.8):
    """Empareja el nombre de la API con un nombre del histórico (o None)."""
    if not api_name or not candidates:
        return None
    mapped = TEAM_MAP.get(api_name, api_name)
    if mapped in candidates:
        return mapped
    norm_map = {_norm(c): c for c in candidates}
    n = _norm(mapped)
    if n in norm_map:
        return norm_map[n]
    close = get_close_matches(n, list(norm_map), n=1, cutoff=cutoff)
    return norm_map[close[0]] if close else None
