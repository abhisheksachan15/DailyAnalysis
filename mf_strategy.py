"""
Indian Mutual Fund momentum strategy (Momentify-style "MF Strategy").

Data (free, no API key):
  * AMFI NAVAll.txt  - every open-ended scheme with its SEBI category  (fund list)
  * api.mfapi.in     - full daily NAV history per scheme code            (prices)

Strategy:
  * Three sleeves - Equity / Hybrid / Debt - each with an allocation % and number of schemes
  * Funds ranked by Return Percent or Sharpe Return over weighted lookback periods (same score as the ETF lab)
  * Filters: entry condition (e.g. NAV above 200 EMA), within X% of 52-week high,
    relative strength vs Nifty 500, minimum history, one fund per SEBI category ("Unique Category")
  * Portfolio is rebuilt on every re-calculation date (monthly / quarterly / half-yearly / yearly, on a
    chosen day of the month): top N funds per sleeve, equal weight inside the sleeve
  * Signal uses NAVs up to the previous business day; switch happens at that day's NAV

Analytical tool only - not investment advice.
"""
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import us_etf_momentum as eng

AMFI_URL = "https://www.amfiindia.com/spages/NAVAll.txt"
AMFI_URLS = ["https://portal.amfiindia.com/spages/NAVAll.txt",
             "https://www.amfiindia.com/spages/NAVAll.txt",
             "https://www.amfiindia.com/spages/NAVAll.txt?t=1"]
MFAPI_URL = "https://api.mfapi.in/mf/{code}"
DATA_DIR = "data"

RISK_PRESETS = {      # sleeve: (allocation %, number of schemes)
    "Aggressive": {"Equity": (75, 6), "Hybrid": (25, 2), "Debt": (0, 0)},
    "Moderate": {"Equity": (50, 4), "Hybrid": (25, 2), "Debt": (25, 2)},
    "Conservative": {"Equity": (25, 2), "Hybrid": (25, 2), "Debt": (50, 3)},
}

DEFAULT_CATEGORIES = {
    "Equity": ["Large Cap Fund", "Large & Mid Cap Fund", "Mid Cap Fund", "Small Cap Fund", "Multi Cap Fund",
               "Flexi Cap Fund", "Focused Fund", "Value Fund", "Contra Fund", "ELSS"],
    "Hybrid": ["Aggressive Hybrid Fund", "Balanced Advantage Fund", "Dynamic Asset Allocation or Balanced Advantage",
               "Multi Asset Allocation", "Equity Savings", "Conservative Hybrid Fund"],
    "Debt": ["Corporate Bond Fund", "Banking and PSU Fund", "Short Duration Fund", "Gilt Fund",
             "Dynamic Bond", "Money Market Fund", "Low Duration Fund"],
}


# --------------------------------------------------------------------------
# Fund list
# --------------------------------------------------------------------------
def parse_amfi(text):
    """Parse AMFI NAVAll.txt into Code, Name, FundHouse, Category, Sleeve, Plan, Option, NAV, NAVDate.
    Handles both layouts: the old 6-column one (plan/option only inside the scheme name) and the newer one
    with separate 'Plan' and 'Option' columns. Column positions are read from the header line."""
    cols = {"code": 0, "name": 3, "nav": 4, "date": 5, "plan": None, "option": None}
    rows, cat_full, house = [], "", ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("scheme code"):
            hdr = [h.strip().lower() for h in line.split(";")]
            for i, h in enumerate(hdr):
                if h.startswith("scheme code"):
                    cols["code"] = i
                elif h.startswith("scheme name"):
                    cols["name"] = i
                elif h == "plan":
                    cols["plan"] = i
                elif h == "option":
                    cols["option"] = i
                elif h.startswith("net asset value"):
                    cols["nav"] = i
                elif h == "date":
                    cols["date"] = i
            continue
        if ";" not in line:
            m = re.match(r".*Schemes\s*\((.+)\)\s*$", line)
            if m:
                cat_full = m.group(1).strip()
            else:
                house = line
            continue
        parts = [x.strip() for x in line.split(";")]
        if len(parts) <= max(v for v in cols.values() if v is not None):
            continue
        typ, _, cat = cat_full.partition(" - ")
        typ = typ.strip()
        sleeve = ("Equity" if typ.startswith("Equity") else "Hybrid" if typ.startswith("Hybrid")
                  else "Debt" if typ.startswith("Debt") else "Other")
        rows.append({"Code": parts[cols["code"]], "Name": parts[cols["name"]], "FundHouse": house,
                     "Category": (cat or typ).strip(), "Sleeve": sleeve,
                     "PlanRaw": parts[cols["plan"]] if cols["plan"] is not None else "",
                     "OptionRaw": parts[cols["option"]] if cols["option"] is not None else "",
                     "NAV": pd.to_numeric(parts[cols["nav"]], errors="coerce"), "NAVDate": parts[cols["date"]]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    plan_txt = (df.PlanRaw.fillna("") + " " + df.Name).str.lower()
    opt_txt = (df.OptionRaw.fillna("") + " " + df.Name).str.lower()
    df["Plan"] = np.where(plan_txt.str.contains("direct"), "Direct", "Regular")
    df["Option"] = np.where(opt_txt.str.contains("idcw|dividend|bonus|payout|reinvest"), "IDCW",
                            np.where(opt_txt.str.contains("growth"), "Growth", "Other"))
    df = df.drop(columns=["PlanRaw", "OptionRaw"])
    low = df.Name.str.lower()
    df = df[~low.str.contains("segregated|unclaimed|fixed term|fmp|interval|close ended|series")]
    return df.reset_index(drop=True)


def _valid_list(df):
    """A real AMFI list has thousands of schemes, most of them Equity/Hybrid/Debt."""
    if df is None or df.empty or "Sleeve" not in df:
        return False
    core = df[df.Sleeve.isin(["Equity", "Hybrid", "Debt"])]
    return len(core) >= 500 and len(direct_growth(df)) >= 100


def fetch_fund_list(refresh=False, data_dir=None, fetcher=None):
    """All open-ended schemes (cached to data/amfi_list_v2.csv). Tries several AMFI addresses and only
    accepts a response that really looks like the AMFI NAV file."""
    import urllib.request
    data_dir = data_dir or DATA_DIR
    path = os.path.join(data_dir, "amfi_list_v2.csv")
    if os.path.exists(path) and not refresh:
        cached = eng._read_plain(path, dtype={"Code": str})
        if cached is not None and _valid_list(cached):
            return cached
    problems = []
    for url in AMFI_URLS:
        try:
            if fetcher:
                raw = fetcher(url)
            else:
                req = urllib.request.Request(url, headers={**eng._UA, "Accept": "text/plain,*/*"})
                raw = urllib.request.urlopen(req, timeout=60).read()
            text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
            df = parse_amfi(text)
            if _valid_list(df):
                os.makedirs(data_dir, exist_ok=True)
                eng._save_csv(df, path, index=False)
                return df
            problems.append(f"{url}: unexpected content ({len(df)} rows parsed; starts with "
                            f"{text[:120]!r})")
        except Exception as e:
            problems.append(f"{url}: {e}")
    raise RuntimeError("Could not get a valid AMFI fund list. " + " | ".join(problems))


def direct_growth(lst):
    if lst is None or lst.empty or "Plan" not in lst:
        return pd.DataFrame(columns=["Code", "Name", "FundHouse", "Category", "Sleeve", "NAV", "NAVDate", "Plan", "Option"])
    return lst[(lst.Plan == "Direct") & (lst.Option == "Growth")].reset_index(drop=True)


# --------------------------------------------------------------------------
# NAV history
# --------------------------------------------------------------------------
def _parse_mfapi(raw):
    js = json.loads(raw)
    data = js.get("data") or []
    if not data:
        return None
    s = pd.Series({pd.to_datetime(d["date"], format="%d-%m-%Y"): pd.to_numeric(d["nav"], errors="coerce")
                   for d in data})
    return s.sort_index().dropna()


def load_navs(codes, refresh=False, data_dir=None, fetcher=None, progress=None, workers=8):
    """Daily NAVs (columns = scheme codes). Cached to data/mf_nav.csv; only missing codes are downloaded
    unless refresh=True (then all requested codes are re-downloaded)."""
    data_dir = data_dir or DATA_DIR
    path = os.path.join(data_dir, "mf_nav.csv")
    if os.environ.get("MF_NAV_CSV"):
        return pd.read_csv(os.environ["MF_NAV_CSV"], index_col=0, parse_dates=True)
    have = eng._read_ts(path) if os.path.exists(path) else pd.DataFrame()
    have.columns = [str(c) for c in have.columns]
    codes = [str(c) for c in codes]
    need = codes if refresh else [c for c in codes if c not in have.columns]
    got, failed = {}, []

    def one(code):
        url = MFAPI_URL.format(code=code)
        if fetcher:
            raw = fetcher(url)
        else:
            import urllib.request
            raw = urllib.request.urlopen(urllib.request.Request(url, headers=eng._UA), timeout=30).read()
        return code, _parse_mfapi(raw)

    if need:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(one, c) for c in need]
            for i, f in enumerate(as_completed(futs)):
                try:
                    code, s = f.result()
                    if s is not None and len(s):
                        got[code] = s
                except Exception:
                    failed.append(None)
                if progress:
                    progress(i + 1, len(need))
        if got:
            new = pd.DataFrame(got)
            have = eng.merge_latest(have, new) if not have.empty else new.sort_index()
            os.makedirs(data_dir, exist_ok=True)
            eng._save_csv(have, path)
    return have[[c for c in codes if c in have.columns]]


# --------------------------------------------------------------------------
# Strategy
# --------------------------------------------------------------------------
@dataclass
class MFConfig:
    start: str = "2016-01-01"
    end: str | None = None
    capital: float = 1_000_000
    sleeves: dict = field(default_factory=lambda: {
        "Equity": (75, 6, tuple(DEFAULT_CATEGORIES["Equity"])),
        "Hybrid": (25, 2, tuple(DEFAULT_CATEGORIES["Hybrid"])),
        "Debt": (0, 0, tuple(DEFAULT_CATEGORIES["Debt"]))})
    rank_criteria: str = "return"          # "return" or "sharpe"
    periods: tuple = (252, 60)
    weights: tuple = (1, 1)
    recalc: str = "Quarterly"              # Monthly | Quarterly | Half-yearly | Yearly
    day_of_month: int = 1
    retracement: float | None = 0.50       # within 50% of 52-week high
    entry_condition: str = "Close above 200 EMA"
    use_rs: bool = False
    rs_rule: str = "Ratio above 200 EMA"
    unique_category: bool = False
    min_history_days: int = 252
    cost_bps: float = 0.0                  # MFs have no brokerage; use this for exit load / slippage
    name: str = "MF strategy"


def recalc_dates(index, cfg):
    """Execution dates: first business day on/after day_of_month in each re-calculation month."""
    idx = pd.DatetimeIndex(index)
    months = {"Monthly": range(1, 13), "Quarterly": (1, 4, 7, 10), "Half-yearly": (1, 7), "Yearly": (1,)}[cfg.recalc]
    out = []
    for (y, m), grp in pd.Series(idx, index=idx).groupby([idx.year, idx.month]):
        if m not in months:
            continue
        after = grp[grp.dt.day >= cfg.day_of_month]
        if len(after):
            out.append(after.iloc[0])
    return out


def compute_mf_signals(nav, meta, cfg, bench=None):
    """score, eligible flags and history length for every fund."""
    score = eng.compute_score(nav, cfg)
    ind = eng.Indicators(nav)
    elig = score.notna() & eng.ENTRY_CONDITIONS[cfg.entry_condition](ind).fillna(False).astype(bool)
    if cfg.retracement is not None:
        elig &= nav >= (1 - cfg.retracement) * ind.high(252)
    if cfg.use_rs and bench is not None:
        ratio = nav.div(bench.reindex(nav.index).ffill(), axis=0)
        elig &= eng.RS_RULES[cfg.rs_rule](ratio).fillna(False).astype(bool)
    hist = nav.notna().cumsum()
    elig &= hist >= cfg.min_history_days
    return score, elig


def pick_funds(score_row, elig_row, meta, cfg):
    """Top N eligible funds per sleeve (optionally one per SEBI category)."""
    picks = {}
    for sleeve, (alloc, n, cats) in cfg.sleeves.items():
        if alloc <= 0 or n <= 0:
            picks[sleeve] = []
            continue
        members = meta[(meta.Sleeve == sleeve) & (meta.Category.isin(cats))].Code
        members = [c for c in members if c in score_row.index]
        cand = score_row[members][elig_row[members]].dropna().sort_values(ascending=False)
        chosen, used = [], set()
        for code in cand.index:
            cat = meta.loc[meta.Code == code, "Category"].iloc[0]
            if cfg.unique_category and cat in used:
                continue
            chosen.append(code)
            used.add(cat)
            if len(chosen) >= n:
                break
        picks[sleeve] = chosen
    return picks


def run_mf_backtest(nav, meta, cfg, bench=None):
    """Returns equity (DataFrame), trades (DataFrame) and rebalance log (list of dicts)."""
    nav = nav.sort_index().ffill()
    meta = meta[meta.Code.isin(nav.columns)].drop_duplicates("Code")
    score, elig = compute_mf_signals(nav, meta, cfg, bench)
    dates = nav.index[nav.index >= pd.Timestamp(cfg.start)]
    if cfg.end:
        dates = dates[dates <= pd.Timestamp(cfg.end)]
    if len(dates) < 30:
        raise ValueError("Not enough NAV data in the chosen period.")
    exec_days = set(recalc_dates(dates, cfg))
    cost = cfg.cost_bps / 10_000
    name_of = dict(zip(meta.Code, meta.Name))
    cat_of = dict(zip(meta.Code, meta.Category))
    sleeve_of = dict(zip(meta.Code, meta.Sleeve))

    cash, pos, trades, eq, log = cfg.capital, {}, [], [], []
    prev_day = None
    for day in dates:
        prices = nav.loc[day]
        if day in exec_days and prev_day is not None:
            picks = pick_funds(score.loc[prev_day], elig.loc[prev_day], meta, cfg)
            value = cash + sum(p["units"] * prices[c] for c, p in pos.items())
            target = {}
            for sleeve, (alloc, n, _) in cfg.sleeves.items():
                for c in picks.get(sleeve, []):
                    target[c] = value * alloc / 100 / max(n, 1)
            before = set(pos)
            # sells (full exits and trims)
            for c in list(pos):
                p, px_ = pos[c], prices[c]
                want = target.get(c, 0.0)
                cur = p["units"] * px_
                if want < cur - 1e-6:
                    sell_units = (cur - want) / px_
                    frac = sell_units / p["units"]
                    proceeds = sell_units * px_ * (1 - cost)
                    p["realized"] += proceeds - p["cost"] * frac
                    p["cost"] *= (1 - frac)
                    p["units"] -= sell_units
                    cash += proceeds
                    if want <= 1e-6:
                        trades.append(dict(Code=c, Fund=name_of.get(c, c), Category=cat_of.get(c, ""),
                                           Sleeve=sleeve_of.get(c, ""), EntryDate=p["entry_date"].date(),
                                           EntryNAV=round(p["entry_nav"], 4), ExitDate=day.date(),
                                           ExitNAV=round(px_, 4), PnL=round(p["realized"], 2),
                                           ReturnPct=round((px_ / p["entry_nav"] - 1) * 100, 2),
                                           DaysHeld=(day - p["entry_date"]).days))
                        del pos[c]
            # buys (new funds and top-ups)
            for c, want in target.items():
                px_ = prices[c]
                cur = pos[c]["units"] * px_ if c in pos else 0.0
                amt = min(want - cur, cash)
                if amt <= 1e-6:
                    continue
                units = amt * (1 - cost) / px_
                if c in pos:
                    pos[c]["units"] += units
                    pos[c]["cost"] += amt
                else:
                    pos[c] = dict(units=units, cost=amt, realized=0.0, entry_date=day, entry_nav=px_)
                cash -= amt
            after = set(pos)
            log.append(dict(Date=day, Signal=prev_day, Incoming=sorted(after - before),
                            Outgoing=sorted(before - after), Holdings=sorted(after),
                            Value=value, Picks=picks))
        held = sum(p["units"] * prices[c] for c, p in pos.items())
        eq.append(dict(Date=day, Equity=cash + held, Cash=cash, Holdings=",".join(sorted(pos))))
        prev_day = day
    last = dates[-1]
    for c, p in pos.items():
        px_ = nav.loc[last, c]
        trades.append(dict(Code=c, Fund=name_of.get(c, c), Category=cat_of.get(c, ""), Sleeve=sleeve_of.get(c, ""),
                           EntryDate=p["entry_date"].date(), EntryNAV=round(p["entry_nav"], 4),
                           ExitDate=last.date(), ExitNAV=round(px_, 4),
                           PnL=round(p["realized"] + p["units"] * px_ - p["cost"], 2),
                           ReturnPct=round((px_ / p["entry_nav"] - 1) * 100, 2),
                           DaysHeld=(last - p["entry_date"]).days, Open=True))
    eqdf = pd.DataFrame(eq).set_index("Date")
    tr = pd.DataFrame(trades)
    if not tr.empty and "Open" not in tr:
        tr["Open"] = False
    if not tr.empty:
        tr["Open"] = tr["Open"].fillna(False).astype(bool)
    return eqdf, tr, log


def fund_table(nav, meta, cfg, bench=None):
    """Ranking table on the latest date: returns, score, overall/sleeve/category rank, eligibility."""
    nav = nav.sort_index().ffill()
    score, elig = compute_mf_signals(nav, meta, cfg, bench)
    d = nav.index[-1]
    hz = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252, "3Y": 756, "5Y": 1260}
    rows = []
    for r in meta[meta.Code.isin(nav.columns)].itertuples():
        s = nav[r.Code].dropna()
        row = {"Code": r.Code, "Fund": r.Name, "Sleeve": r.Sleeve, "Category": r.Category,
               "Score": score.loc[d, r.Code], "Eligible": bool(elig.loc[d, r.Code]),
               "NAV": s.iloc[-1] if len(s) else np.nan, "History (yrs)": round(len(s) / 252, 1)}
        for k, n in hz.items():
            row[k] = (s.iloc[-1] / s.iloc[-1 - n] - 1) * 100 if len(s) > n else np.nan
        rows.append(row)
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["Sleeve rank"] = t.groupby("Sleeve").Score.rank(ascending=False, method="min")
    t["Category rank"] = t.groupby("Category").Score.rank(ascending=False, method="min")
    return t.sort_values(["Sleeve", "Sleeve rank"])
