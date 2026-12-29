#!/usr/bin/env python3
"""Download and verify the scIB human pancreas multi-technology dataset.

Source: Luecken et al., Nature Methods 19, 41-50 (2022)
Figshare DOI: 10.6084/m9.figshare.12420968.v8
Primary studies aggregated: GSE84133 (Baron), GSE85241 (Muraro), E-MTAB-5061 (Segerstolpe),
GSE83139 (Wang), GSE81608 (Xin), GSE81076 (Grun).
"""
from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from integration_bench.data import (  # noqa: E402
    EXPECTED_MD5,
    EXPECTED_SHA256,
    FIGSHARE_URL,
    FILENAME,
    file_hash,
)

RAW = ROOT / "data" / "raw"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / FILENAME
    if dest.exists() and file_hash(dest, "sha256") == EXPECTED_SHA256:
        print(f"present  {FILENAME}")
        return
    print(f"download {FIGSHARE_URL}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(FIGSHARE_URL, timeout=600) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.replace(dest)
    got_md5 = file_hash(dest, "md5")
    got_sha = file_hash(dest, "sha256")
    if got_md5 != EXPECTED_MD5 or got_sha != EXPECTED_SHA256:
        raise SystemExit(f"checksum mismatch: md5={got_md5}, sha256={got_sha}")
    print(f"verified {FILENAME} (sha256={got_sha})")


if __name__ == "__main__":
    main()
