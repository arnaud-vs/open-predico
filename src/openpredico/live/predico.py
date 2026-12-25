"""Minimal Predico API client. Docs: https://predico.inesctec.pt/docs/

Credentials from PREDICO_EMAIL / PREDICO_PASSWORD; base URL from the env var named in URL_VAR.
Never log forecast values: live forecasts stay private until the gate closes.
"""

import os

import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

QUANTILES = ("q10", "q50", "q90")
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

    def scores(self, challenges: list[dict]) -> pd.DataFrame:
        """Predico's official scores of our submissions, with our rank among N participants.

        Only `personal_metrics`: other forecasters' results (`general_metrics`) are never kept.
        Challenges not evaluated yet return no rows.
        """
        rows = []
        for c in challenges:
            try:
                data = self._get("market/challenge/submission-scores", challenge=c["id"])["data"]
            except requests.HTTPError:
                continue  # not evaluated yet
            for m in data.get("personal_metrics", []) if isinstance(data, dict) else []:
                rows.append(
                    {
                        "day": str(c["target_day"])[:10],
                        "variable": m["variable"],
                        "metric": m["metric"],
                        "value": m["value"],
                        "rank": m["rank"],
                        "participants": m["total_participants"],
                    }
                )
        return pd.DataFrame(
            rows, columns=["day", "variable", "metric", "value", "rank", "participants"]
        )

    def open_challenges(self, resource_name: str) -> list[dict]:
        return self._get("market/challenge", open_only="true", resource_name=resource_name)["data"]
