"""Decide, once and by whole match, what each match may be used for."""
import hashlib

# The final exam. Never train or tune on these.
LOCKED = {(55, 282): "Euro 2024", (9, 281): "Bundesliga 2023/24"}
VALIDATION_SHARE = 0.15


def split_of(match_id, competition_id, season_id):
    if (competition_id, season_id) in LOCKED:
        return "test"
    h = int(hashlib.md5(str(match_id).encode()).hexdigest(), 16) % 10_000
    return "val" if h < VALIDATION_SHARE * 10_000 else "train"
