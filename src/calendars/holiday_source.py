"""Adapter around the `holidays-es` package (github.com/rsolanodev/holidays-es).

That package scrapes calendarioslaborales.com, which is the authoritative
Spanish labour calendar, and returns all three tiers (national / regional /
local) at PROVINCE granularity -- 63 provinces. That is better data than any
hand-maintained table, and in particular it is the only practical source for
*local* fiestas patronales, which are set per municipality and cannot be
derived from a rule.

Four things make it unusable directly in a forecasting pipeline, all handled
here rather than by patching the upstream package:

1. FUTURE YEARS ARE BLOCKED BY DEFAULT.
   `_validate_year` sets `max_year = datetime.now().year`, so any year beyond
   the current one raises YearError. For a 42-day horizon this breaks from
   roughly 20 November onward, when the forecast window crosses into next
   year. Spanish calendars are published in the BOE months ahead, so the
   restriction is unnecessary -- and it is overridable via `max_year`.
   Fixed by passing `max_year=year` explicitly on every call.

2. IT IS A LIVE NETWORK SCRAPER.
   Every instantiation performs an HTTP GET and parses HTML. A training run
   touching 3 years x N provinces would issue dozens of requests, be slow,
   and fail entirely offline or if the upstream site changes its markup.
   Fixed by caching to JSON on first fetch and reading from disk thereafter.

3. NO DATA BEFORE 2006.
   `min_year = 2006`. Not a problem for current data, but it silently limits
   any historical backfill.

4. A SCRAPE CAN SILENTLY RETURN NOTHING.
   If the page structure changes, `_parse_holidays` returns an empty tuple
   rather than raising -- so a training run would proceed with every holiday
   flag set to zero and nobody would notice until accuracy dropped. Fixed by
   validating the result (Spain has 12-16 holidays/yr; fewer than 8 means the
   scrape failed) and falling back to the computed calendar.

The fallback matters: `calendar_es.py` computes national + regional holidays
from first principles with no network dependency. It cannot know local
fiestas, but it never fails. This module prefers the scraper and degrades to
the computation, so the pipeline always has a calendar.
"""

import datetime
import json
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "holiday_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MIN_PLAUSIBLE_HOLIDAYS = 8

_WARNED = set()


def _warn_once(key, msg):
    if key not in _WARNED:
        print(f"  [holidays_es] {msg}")
        _WARNED.add(key)


def _cache_path(province, year):
    return CACHE_DIR / f"{province}_{year}.json"


def fetch_year(province, year, use_cache=True):
    """Return [{date, scope, description}] for one province-year.

    Tries cache -> scraper -> computed fallback, in that order.
    """
    cache = _cache_path(province, year)
    if use_cache and cache.exists():
        try:
            return json.loads(cache.read_text())
        except (json.JSONDecodeError, OSError):
            pass  # corrupt cache -> refetch

    rows = _scrape(province, year)
    if rows is None:
        rows = _computed_fallback(province, year)
    else:
        try:
            cache.write_text(json.dumps(rows, indent=1))
        except OSError:
            pass
    return rows


# The site uses its own URL slugs, which do not always match the province
# name. Verified against live 2027 pages: "la-coruna" 404s, "a-coruna" works
# (the Galician form). A wrong slug silently falls back to the computed
# calendar and loses that province's local fiestas.
URL_SLUG = {
    "la-coruna": "a-coruna",
}

MONTHS_ES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
             "agosto", "septiembre", "octubre", "noviembre", "diciembre")


def _scrape_direct(province, year):
    """Fetch calendarioslaborales.com directly, bypassing the package.

    The published `holidays-es` versions could not be used as-is here:
      - the PyPI release (older API) has a scraper that no longer matches the
        site markup and returns nothing;
      - the GitHub HEAD requires Python 3.10+ (`int | None` annotations).

    The underlying SOURCE is fine -- 2027 pages return HTTP 200 with intact
    markup and correct `national`/`regional`/`local` span classes. So this
    reimplements the ~20 lines of parsing directly, which also removes the
    dependency entirely. Returns None on any failure.
    """
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError:
        return None

    slug = URL_SLUG.get(str(province).lower(), str(province).lower())
    url = (f"https://www.calendarioslaborales.com/"
           f"calendario-laboral-{slug}-{year}.htm")
    try:
        r = requests.get(url, timeout=20,
                         headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
    except Exception:
        return None

    soup = BeautifulSoup(r.content, "html.parser")
    rows = []
    for month_div in soup.find_all("div", class_="month"):
        name_tag = month_div.find("div", class_="month-name")
        if not name_tag:
            continue
        mname = name_tag.text.strip().lower()
        if mname not in MONTHS_ES:
            continue
        month = MONTHS_ES.index(mname) + 1
        for li in month_div.find_all("li"):
            span = li.find("span")
            if not span or not span.has_attr("class"):
                continue
            scope = span["class"][0]
            if scope not in ("national", "regional", "local"):
                continue
            try:
                day = int(span.text.strip().split()[0])
                date = datetime.date(year, month, day)
            except (ValueError, IndexError):
                continue
            desc = li.text.replace(span.text, "").replace("–", "").strip()
            desc = " ".join(desc.split())
            rows.append({"date": date.isoformat(), "scope": scope,
                         "description": desc})
    return rows or None


def _scrape(province, year):
    """Fetch via holidays-es, falling back to a direct fetch."""
    direct = _scrape_direct(province, year)
    if direct and len(direct) >= MIN_PLAUSIBLE_HOLIDAYS:
        return direct

    try:
        from holidays_es import HolidaySpain, Province
    except ImportError:
        _warn_once("import", "holidays-es not installed -- using computed "
                             "calendar (no local fiestas). "
                             "pip install holidays-es")
        return None

    try:
        prov = Province(province) if not isinstance(province, Province) else province
    except ValueError:
        _warn_once(f"prov:{province}", f"unknown province '{province}' -- "
                                       "using computed calendar")
        return None

    try:
        # max_year=year is the fix for issue (1): without it the package
        # refuses any year beyond today's, which breaks a 42-day horizon
        # every November.
        hs = HolidaySpain(province=prov, year=year, max_year=max(year, 2100))
    except Exception as e:                       # network, HTTP, parse, year
        _warn_once(f"fetch:{year}", f"fetch failed for {province} {year} "
                                    f"({type(e).__name__}) -- using computed "
                                    f"calendar")
        return None

    rows = [{"date": h.date.isoformat(),
             "scope": h.scope.value,
             "description": h.description} for h in hs.holidays]

    # Issue (4): an empty or near-empty result means the scrape silently
    # failed. Better to fall back than to train with all-zero holiday flags.
    if len(rows) < MIN_PLAUSIBLE_HOLIDAYS:
        _warn_once(f"thin:{year}", f"only {len(rows)} holidays for {province} "
                                   f"{year} -- implausible, using computed "
                                   f"calendar")
        return None
    return rows


def _computed_fallback(province, year):
    """National + regional holidays computed with no network access."""
    from calendar_es import spanish_holidays, PROVINCE_TO_REGION

    region = PROVINCE_TO_REGION.get(str(province).lower())
    hol = spanish_holidays([year], region=region, with_scope=True)
    # Local fiestas cannot be computed -- they are municipal decisions with no
    # rule behind them. Only the scraper can supply those.
    return [{"date": d.date().isoformat(),
             "scope": scope,
             "description": name}
            for d, (name, scope) in sorted(hol.items())]
