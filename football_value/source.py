"""Read StatsBomb Open Data straight from GitHub, one file at a time."""
import http.client
import json
import time
import urllib.error
import urllib.request

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/"


def fetch(path, tries=4):
    """Return parsed JSON. Raises FileNotFoundError if the file does not exist."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(BASE + path, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise FileNotFoundError(path) from e
            if attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError,
                http.client.HTTPException, ValueError):
            if attempt == tries - 1:
                raise
        time.sleep(2**attempt)


def all_matches():
    """One dict per match in the free data, with the fields this project uses."""
    out = []
    for c in fetch("competitions.json"):
        for m in fetch(f"matches/{c['competition_id']}/{c['season_id']}.json"):
            out.append({
                "match_id": m["match_id"],
                "competition_id": c["competition_id"],
                "season_id": c["season_id"],
                "competition": c["competition_name"],
                "season": c["season_name"],
                "gender": c["competition_gender"],
                "international": c["competition_international"],
                "date": m["match_date"],
                "home_id": m["home_team"]["home_team_id"],
                "home": m["home_team"]["home_team_name"],
                "away_id": m["away_team"]["away_team_id"],
                "away": m["away_team"]["away_team_name"],
                "home_score": m["home_score"],
                "away_score": m["away_score"],
                "listed_360": m.get("match_status_360") == "available",
            })
    return out
