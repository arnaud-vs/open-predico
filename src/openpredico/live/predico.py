"""Minimal Predico API client. Docs: https://predico.inesctec.pt/docs/

Credentials from PREDICO_EMAIL / PREDICO_PASSWORD; base URL from the env var named in URL_VAR.
Never log forecast values: live forecasts stay private until the gate closes.
"""

import os

import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

QUANTILES = ("q10", "q50", "q90")
MONTHLY, LEADERBOARD = "market/report/monthly-stats/list/", "market/forecaster-leaderboard/series/"
TRACKS = {"deterministic": "rmse", "probabilistic": "winkler"}  # Predico's ranking tracks
OFFICIAL = ["day", "horizon", "track", "metric", "value", "rank", "participants", "median", "best",
            "standing", "standing_of"]  # fmt: skip
# production since 2026-11-13; "PREDICO_PLAYGROUND_URL" for dry runs
URL_VAR = "PREDICO_URL"
# Predico reset connections at about half the ticks from 2026-12-23 19:00 UTC (login included),
# so every call retries, POSTs too: a token request is harmless to repeat and a resubmission
# replaces the same forecast. Waits 2..16 s.
_session = requests.Session()
_session.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=4, backoff_factor=2, status_forcelist=[502, 503, 504], allowed_methods=None
        )
    ),
)


class Predico:
    def __init__(self, url_var: str = URL_VAR) -> None:
        url = os.environ[url_var]  # no silent fallback to production
        self.api = ("" if "://" in url else "https://") + url.rstrip("/") + "/api/v1"
        resp = _session.post(
            f"{self.api}/token",
            data={"email": os.environ["PREDICO_EMAIL"], "password": os.environ["PREDICO_PASSWORD"]},
            timeout=30,
        )
        resp.raise_for_status()
        # ponytail: access token lasts ~1 h, one run takes seconds; add refresh if runs get long
        self.headers = {
            "Authorization": f"Bearer {resp.json()['access']}",
            "Accept": "application/json",
        }

    def _get(self, path: str, **params) -> dict:
        resp = _session.get(f"{self.api}/{path}", params=params, headers=self.headers, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def resource_id(self, name: str) -> str:
        return self._get("user/resource/", resource_name=name)["data"][0]["id"]

    def submit_continuous(self, resource_id: str, fc: pd.DataFrame) -> None:
        """Send q10/q50/q90 columns of `fc` (UTC 15-min index), one request per quantile."""
        stamps = fc.index.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        for q in QUANTILES:
            body = {
                "variable": q,
                "forecasts": [
                    {"datetime": t, "value": round(float(v), 3)}
                    for t, v in zip(stamps, fc[q], strict=True)
                ],
            }
            resp = _session.post(
                f"{self.api}/market/continuous-forecasts/{resource_id}",
                json=body,
                headers=self.headers,
                timeout=30,
            )
            if resp.status_code != 201:
                # status + server message only; the body we sent contains forecast values
                raise RuntimeError(f"{q}: HTTP {resp.status_code}: {resp.text[:500]}")

    def coverage(self) -> dict:
        """Per-challenge readiness before the gate (`ready`, `source`)."""
        return self._get("market/session/coverage")

    def our_challenges(self, resource_name: str, since: str | None = None) -> list[dict]:
        """Day-ahead D+1 challenges of the resource for which Predico registered a session
        submission of ours, with target day on or after `since` (YYYY-MM-DD; None: all). Callers
        fetch each one. Intraday and D+2..D+10 challenges (Elia, since 2026-12) are left out: they
        overlap D+1's quarter-hours, and the last registered submission would win."""
        subs = {
            s["market_session_challenge"] for s in self._get("market/challenge/submission")["data"]
        }
        # ponytail: the two list calls still return every challenge ever (one request each);
        # filtered here because no server-side date filter is documented
        challenges = self._get("market/challenge", resource_name=resource_name)["data"]
        return [
            c
            for c in challenges
            if c["id"] in subs
            and c.get("challenge_type", "day_ahead") == "day_ahead"
            and c.get("horizon_offset", 1) == 1
            and (since is None or str(c["target_day"])[:10] >= since)
        ]

    def submitted_forecasts(self, challenges: list[dict]) -> pd.DataFrame:
        """What Predico registered as our session submissions: q10/q50/q90 on a UTC index."""
        rows = []
        for c in challenges:
            rows += self._get("market/challenge/submission/forecasts", challenge=c["id"])["data"]
        if not rows:
            return pd.DataFrame(columns=list(QUANTILES), index=pd.DatetimeIndex([], tz="UTC"))
        df = pd.DataFrame(rows).assign(datetime=lambda d: pd.to_datetime(d.datetime, utc=True))
        df = df.sort_values("registered_at")  # a resubmission replaces the earlier one
        wide = df.pivot_table("value", "datetime", "variable", aggfunc="last")
        return wide.reindex(columns=list(QUANTILES)).rename_axis(index=None, columns=None)

    def official(self, resource_name: str, months: list[pd.Period], horizons=(1,)) -> pd.DataFrame:
        """Predico's official daily scores per month, horizon and track (OFFICIAL columns).

        Other forecasters appear only as anonymous aggregates (`median`, `best`, `participants`,
        `standing_of`); aliases and user ids are dropped here and never stored.
        """
        rid, frames = self.resource_id(resource_name), []
        for m in months:
            start, end = f"{m.start_time:%Y-%m-%d}", f"{m.end_time:%Y-%m-%d}"
            for h in horizons:
                for track in TRACKS:
                    q = dict(resource=rid, horizon_offset=h, track=track)
                    period = dict(start_date=start, end_date=end)
                    try:
                        stats = self._get(MONTHLY, **q, year=m.year, month=m.month)["data"]
                        days = self._get(LEADERBOARD, **q, **period, grain="day")["data"]
                        month = self._get(LEADERBOARD, **q, **period, grain="month")["data"]
                        me = stats["user_id"]
                    except (requests.HTTPError, KeyError, TypeError):
                        continue  # no scored day yet for that month, horizon or track
                    df = aggregate(days, month, me)
                    frames.append(df.assign(horizon=h, track=track))
        out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return out.reindex(columns=OFFICIAL)

    def open_challenges(self, resource_name: str) -> list[dict]:
        return self._get("market/challenge", open_only="true", resource_name=resource_name)["data"]


def aggregate(days: dict, month: dict, me: str) -> pd.DataFrame:
    """One row per scored day from leaderboard series (grain day and month): the forecaster's
    score and rank, the Median forecast (score of the median-ranked forecaster that day), the
    Best forecaster (the best monthly average, their score that day) and the month-to-date
    standing. Only these anonymous aggregates leave this function."""
    best = (days.get("summary") or {}).get("best_forecaster") or {}
    rows_m = (month.get("buckets") or [{}])[-1].get("rows", [])
    standing = next((r["rank"] for r in rows_m if r["user_id"] == me), None)
    out = []
    for b in days.get("buckets", []):
        rows = sorted(b.get("rows", []), key=lambda r: r["rank"])
        mine = next((r for r in rows if r["user_id"] == me), None)
        if not rows or mine is None:
            continue
        top = next((r["avg_score"] for r in rows if r["user_id"] == best.get("user_id")), None)
        out.append(
            {
                "day": b["start"][:10],
                "metric": TRACKS.get(days.get("track"), days.get("metric")),
                "value": mine["avg_score"],
                "rank": mine["rank"],
                "participants": b.get("n_participants", len(rows)),
                "median": rows[(len(rows) - 1) // 2]["avg_score"],
                "best": top,
                "standing": standing,
                "standing_of": len(rows_m),
            }
        )
    return pd.DataFrame(out)
