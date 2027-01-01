"""Minutes each player spent on the pitch, from line-ups, substitutions and red cards."""
OFF = {"Red Card", "Second Yellow"}


def minutes_played(events):
    end = max((e["minute"] + e["second"] / 60 for e in events
               if e["type"]["name"] == "Half End" and e["period"] < 5), default=90)
    on, off, who = {}, {}, {}
    for e in events:
        kind, t = e["type"]["name"], e["minute"] + e["second"] / 60
        if kind == "Starting XI":
            for p in e["tactics"]["lineup"]:
                on[p["player"]["id"]] = 0.0
                who[p["player"]["id"]] = (p["player"]["name"], e["team"]["name"])
        elif kind == "Substitution":
            off[e["player"]["id"]] = t
            r = e["substitution"]["replacement"]
            on[r["id"]] = t
            who[r["id"]] = (r["name"], e["team"]["name"])
        card = ((e.get("foul_committed") or e.get("bad_behaviour") or {}).get("card") or {}).get("name")
        if card in OFF and e.get("player"):
            off.setdefault(e["player"]["id"], t)
    return [(p, *who[p], max(0.0, off.get(p, end) - t)) for p, t in on.items()]
