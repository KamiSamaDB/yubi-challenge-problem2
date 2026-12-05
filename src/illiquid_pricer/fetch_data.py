"""Re-download the vendored market data from FRED and rewrite data/SHA256SUMS.

The engine never touches the network at run time; this module exists so the data's
provenance is reproducible and auditable:  python -m illiquid_pricer fetch-data
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from .marketdata import OAS_SERIES, TREASURY_SERIES

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2018-01-01"


def fetch(data_dir: Path) -> None:
    raw = data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    series = [s for s, _ in TREASURY_SERIES] + list(OAS_SERIES.values())
    lines = []
    for sid in sorted(series):
        req = urllib.request.Request(URL.format(sid=sid), headers={"User-Agent": "illiquid-pricer/1.0"})
        body = urllib.request.urlopen(req, timeout=60).read()
        (raw / f"{sid}.csv").write_bytes(body)
        lines.append(f"{hashlib.sha256(body).hexdigest()} *{sid}.csv")
        print(f"fetched {sid}: {body.count(b'\n') - 1} rows")
    (data_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n")
