"""Archive of Elia's most recent Belgian PV forecast (ods210, overwritten every 15 min).

Elia keeps only the latest vintage, so without this archive its intraday forecast can be scored
at one lead only. Each snapshot: `mostrecentforecast` and its 10/90 band for Belgium Total from
one hour back to 48 h ahead, stamped with the fetch time (`fetched`, UTC). Public data
(Elia Open Data), so the daily files go to the public `benchmark` dataset:
`archive/elia_mr/<YYYY-MM-DD>.parquet` (UTC day of `fetched`).
"""

import pandas as pd
import requests

from openpredico.data.tso.elia import BASE_URL, TOTAL

FIELDS = ["mostrecentforecast", "mostrecentconfidence10", "mostrecentconfidence90"]


def snapshot(now: pd.Timestamp) -> pd.DataFrame:
    lo, hi = now.floor("15min") - pd.Timedelta(hours=1), now + pd.Timedelta(hours=48)
    where = f"{TOTAL} and datetime >= date'{lo:%Y-%m-%dT%H:%M:%SZ}'"
    where += f" and datetime < date'{hi:%Y-%m-%dT%H:%M:%SZ}'"
    resp = requests.get(
        f"{BASE_URL}/ods210/exports/json",
        params={"select": "datetime, " + ", ".join(FIELDS), "where": where},
        timeout=60,
    )
    resp.raise_for_status()
    df = pd.DataFrame(resp.json(), columns=["datetime", *FIELDS])
    df.index = pd.to_datetime(df.pop("datetime"), utc=True).rename("time")
    df = df.astype(float).dropna(how="all").sort_index()
    return df[~df.index.duplicated()].assign(fetched=now)
