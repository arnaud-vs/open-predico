# Wind pair (50Hertz wind, research)

A separate workflow on purpose, kept for a research group: T0 + Timestral-209M members, a
learned onshore / mean offshore pair and rolling conformal Q10/Q90 (`conformal.py`, not a
baseline). Its own Modal app (`modal_app.py`, `open-predico-wind-pair`) builds a candidate at
13:00 Berlin; the main submission (live/submission) uses it at 14:15 only if a verified same-day
pair is readable, else its own D+1 forecast. Its datasets are expected to be deprecated ~2027.

Leave it alone unless it breaks. Don't redeploy its app without the maintainer's OK.

| File | Role |
|---|---|
| `producer.py` | sources -> members -> pair -> conformal -> private HF bundle |
| `model.py`, `timestral.py`, `conformal.py` | the pair recipe, the Timestral adapter, the tails |
| `weather.py` | its own point weather (the main ECMWF groups stay untouched) |
| `bundle.py`, `state.py`, `consumer.py` | candidate bundle, private state, handoff to submission |
| `build_seed.py` | builds the bootstrap seed (`assets/wind-pair/`, public, reviewed) |

Outside this folder: `requirements/wind-pair.*` (its image), `assets/wind-pair/` (seed, checksum,
audit), `configs/live/wind_pair.toml`. Operations, deploy and rollback:
[docs/wind-pair-operations.md](../../../docs/wind-pair-operations.md).
