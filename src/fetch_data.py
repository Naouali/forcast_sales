"""Download every dataset the project uses.

All source data is fetched from public URLs, so none of it is kept in the
repo. Run this once after cloning:

    python3 fetch_data.py            # everything
    python3 fetch_data.py rossmann   # just one

Datasets
--------
rossmann     1,115 German drugstores, daily, 2013-01 -> 2015-07 (2.58 yr).
             The main modelling dataset. README section 3.
spain        Agencia Tributaria SII "Ventas diarias", sector I. Hostelería --
             real Spanish restaurant/bar/hotel daily sales, 2017 -> present.
             National aggregate. README section 15.5.
restaurants  Recruit Restaurant visitor counts, 817 Japanese restaurants,
             daily, per store. README section 15.7.
"""

import io
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UA = {"User-Agent": "Mozilla/5.0"}

SOURCES = {
    "rossmann": {
        "url": "http://files.fast.ai/part2/lesson14/rossmann.tgz",
        "dest": ROOT / "data",
        "files": ["train.csv", "store.csv"],
    },
    "spain": {
        "url": ("https://sede.agenciatributaria.gob.es/static_files/AEAT/"
                "Estudios/Estadisticas/Informes_Estadisticos/Informes_Ventas/"
                "Ventas_diarias/BdDHoja_Diarias_SII.csv"),
        "dest": ROOT / "data_es",
        "files": ["es_hosteleria_daily.csv"],
    },
    "restaurants": {
        "url": ("https://huggingface.co/datasets/autogluon/fev_datasets/"
                "resolve/main/restaurant/train-00000-of-00001.parquet"),
        "dest": ROOT / "data_rest",
        "files": ["restaurant_daily.csv"],
    },
}


def _get(url, timeout=300):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_rossmann(dest):
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "train.csv").exists():
        print("  rossmann already present")
        return
    print("  downloading rossmann.tgz (~7.7MB) ...")
    blob = _get(SOURCES["rossmann"]["url"])
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as t:
        for name in ("train.csv", "store.csv"):
            m = t.getmember(name)
            with open(dest / name, "wb") as f:
                f.write(t.extractfile(m).read())
    print(f"  -> {dest}/train.csv, store.csv")


def fetch_spain(dest):
    """Extract the Hostelería column from the SII wide CSV.

    The source is a 34MB multi-header sheet with 1,297 columns; only the
    (Ventas interiores, I. Hostelería, Original, Nivel) column is wanted.
    """
    import pandas as pd

    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "es_hosteleria_daily.csv"
    if out.exists():
        print("  spain already present")
        return
    print("  downloading SII ventas diarias (~34MB) ...")
    blob = _get(SOURCES["spain"]["url"])
    raw = pd.read_csv(io.BytesIO(blob), sep=";", encoding="latin-1",
                      header=None, low_memory=False)
    h0, h1, h2, h3 = [raw.iloc[i].fillna("").astype(str) for i in range(4)]
    cols = [c for c in range(raw.shape[1])
            if "Hosteler" in h1[c] and h0[c].strip() == "Ventas interiores"
            and h2[c].strip() == "Original" and h3[c].strip() == "Nivel"]
    if not cols:
        raise SystemExit("  ! Hostelería column not found -- source layout changed")
    df = pd.DataFrame({
        "Date": pd.to_datetime(raw.iloc[4:, 0], format="%d/%m/%Y",
                               errors="coerce"),
        "Sales": pd.to_numeric(raw.iloc[4:, cols[0]], errors="coerce"),
    }).dropna()
    df.to_csv(out, index=False)
    print(f"  -> {out} ({len(df):,} days)")


def fetch_restaurants(dest):
    """Flatten the Recruit Restaurant parquet into a tidy daily frame."""
    import pandas as pd

    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "restaurant_daily.csv"
    if out.exists():
        print("  restaurants already present")
        return
    print("  downloading restaurant parquet (~0.4MB) ...")
    blob = _get(SOURCES["restaurants"]["url"])
    d = pd.read_parquet(io.BytesIO(blob))
    rows = [pd.DataFrame({"store": r.id, "Date": r.timestamp,
                          "Sales": r.target, "genre": r.air_genre_name,
                          "area": r.air_area_name})
            for _, r in d.iterrows()]
    f = pd.concat(rows, ignore_index=True)
    f.to_csv(out, index=False)
    print(f"  -> {out} ({len(f):,} store-days, {f.store.nunique()} stores)")


FETCHERS = {"rossmann": fetch_rossmann, "spain": fetch_spain,
            "restaurants": fetch_restaurants}


def main():
    want = sys.argv[1:] or list(FETCHERS)
    for name in want:
        if name not in FETCHERS:
            print(f"unknown dataset '{name}' -- choose from {list(FETCHERS)}")
            continue
        print(f"\n[{name}]")
        try:
            FETCHERS[name](SOURCES[name]["dest"])
        except Exception as e:
            print(f"  ! failed: {type(e).__name__}: {e}")
    print("\ndone")


if __name__ == "__main__":
    main()
