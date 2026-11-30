# SPDX-License-Identifier: GPL-3.0-or-later
"""D13 tariff panel, stage 4: applied tariffs on BACI flows (docs/tariff_panel_plan.md §4, §6).

Inputs (build/baci/tariff, from tariff_stage.py, tariff_chains.py, tariff_trains.py):
flows/y<t>.parquet, chains.parquet, trains/{mfn,pref}.parquet; raw/baci (the previous
edition's file, for the fill), raw/wits_trains/{AllCountries,TRAINSPreferenceBenficiaries}.xls and the live
beneficiaries table (LIVE_GROUPS).

Rules (STATE.md Decisions 2026-11-23 T1-T7, 2026-11-29 §5 and §6):
  T1  applied = preferential rate where TRAINS has one for (importer, exporter, HS6, t), else
      MFN; rates are SimpleAverage (percent) over the HS6's national lines. A preferential row's
      average already uses MFN on its lines without a preference (TRAINS help: Nbr_MFN_Lines).
  T2  Nbr_AVE_Lines is 0 in every MFN row of this download: no average contains an AVE, and
      lines that are not ad valorem are left out of it (Nbr_NA_Lines). Cells with such lines
      are flagged `na_lines`.
  T3  chains (tariff_chains.py); a reporter whose TRAINS nomenclature lags the edition in force
      has its codes carried forward along the chain (one-to-one links only), the rest dropped;
      files newer than the edition in force are dropped (Q4).
  T4  no interpolation: a reporter-year without a file has no tariff.
  T5  group partners expanded with the beneficiary lists (groups()). A row (partner = country,
      ExcludedFrom = group) is that country's own rate after exclusion from the group's
      preference; it replaces the group's rate for that country. Group codes no list has
      cannot be expanded: their rows are dropped and the cells they could touch flagged
      `unknown_group` (the 2026-11-22 list lacked 229 codes, all 2018-2023; the live table
      has all but the blank code).
  T6  EU (EUN, 918) = its member states in year t, as reporter, as a partner and inside partner
      groups (§6 choice 3: a group with >= 10 of the EU15 states and <= 6 others has its EU part replaced by the members
      in t). A member state's own file is dropped in years EUN covers it. Trade between two
      members in t has applied tariff 0, flagged `intra_eu`.
  T7  `within` flags Min_Rate != Max_Rate on the row the applied rate comes from.
  §6.1  a pair-year absent from the in-force edition's BACI file is filled from the previous
      edition's file, codes carried through one-to-one links, flagged `filled`.
  §6.2  several preferential regimes for one partner: the lowest rate (WITS effectively applied
      tariff, "the lowest available tariff").
  Q5  `blp_drop` marks cells BLP's Appendix A rule would drop: no preferential rate listed and
      MFN > 0 (outside the EU).

Writes build/baci/tariff/panel/:
  y<t>.parquet  t, i, j, k (in-force code), chain, v, q, edition, filled, mfn, pref, applied
                (percent; ln(1 + applied/100) is left to stage 5), and flags has_pref, intra_eu,
                within, na_lines, unknown_group, blp_drop, pref_gt_mfn, lag (reporter's
                nomenclature lag, -1 when no MFN file)
  mfn/y<t>.parquet  j, k, mfn, min_rate, max_rate, n_na, n_lines, lag (for the PPML zeros)
  pref/y<t>.parquet j, i, k, pref, min_rate, max_rate, n_regimes
  countries.parquet TRAINS code -> BACI code by year; panel_summary.json

    cd /srv/dfeols && .venv/bin/python -I repo/replication/baci/tariff_panel.py \
        --raw raw --tariff build/baci/tariff --workers 4 [--years 1996 2007]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import RELEASE  # noqa: E402
from tariff_stage import EDITIONS, LAST_YEAR, in_force  # noqa: E402

YEARS = range(EDITIONS[0][1], LAST_YEAR + 1)
EU_JOIN = {**{c: 1958 for c in ("BEL", "DEU", "FRA", "ITA", "LUX", "NLD")},
           **{c: 1973 for c in ("DNK", "IRL", "GBR")}, "GRC": 1981, "ESP": 1986, "PRT": 1986,
           **{c: 1995 for c in ("AUT", "FIN", "SWE")},
           **{c: 2004 for c in ("CYP", "CZE", "EST", "HUN", "LVA", "LTU", "MLT", "POL", "SVK", "SVN")},
           "BGR": 2007, "ROU": 2007, "HRV": 2013}  # fmt: skip
EU_LEAVE = {"GBR": 2020}  # last year in the EU's customs territory (transition to end-2020)
EU_GROUP_MIN = 10  # a partner group with at least this many EU15 states is an "EU group" (T6); GSP
# lists hold many later members (POL, HUN, BGR, ...) before they joined, never 10 of the EU15;
EU_GROUP_MAX_OTHER = 6  # ...and at most this many members outside the EU (EEA, EU + EFTA: 4-5;
# OECD 9 and "Developed Market Economy" 18 are not EU groups)
# TRAINS numeric codes missing from AllCountries.xls (Comtrade-style codes, as BACI's)
NUM_ISO = {579: "NOR", 757: "CHE", 842: "USA", 729: "SDN", 736: "SDN", 688: "SRB", 699: "IND", 711: "ZAF",
           251: "FRA", 490: "S19", 728: "SSD", 532: "ANT", 918: "EUN"}  # fmt: skip
ISO_ALIAS = {"ROM": "ROU", "ZAR": "COD", "TMP": "TLS", "MNT": "MNE", "SUD": "SDN", "SER": "SCG", "YUG": "SCG",
             "BLX": "BEL", "TWN": "S19"}  # fmt: skip
SACU = ("BWA", "LSO", "NAM", "SWZ")  # in BACI's 711 (SACU) to 1999, with ZAF, whose tariff it is


def _xls(path: Path):
    import polars as pl
    import xlrd

    sh = xlrd.open_workbook(str(path)).sheet_by_index(0)
    rows = [[str(c.value).strip() for c in sh.row(r)] for r in range(sh.nrows)]
    return pl.DataFrame(rows[1:], schema=rows[0], orient="row")


def _int(s: str) -> int | None:
    s = s.strip().removesuffix(".0")
    return int(s) if s.isdigit() else None


def eu_members(t: int) -> list[str]:
    return sorted(c for c, y in EU_JOIN.items() if y <= t and t <= EU_LEAVE.get(c, 9999))


def baci_codes(iso: str, t: int, by_iso: dict[str, list[int]], present: dict[int, set[int]]) -> list[int]:
    """BACI country codes for an ISO3 (after ISO_ALIAS) in year t, kept only if BACI has
    trade for the code in t."""
    if iso in ("SCG", "SRB"):
        out = [891] if t <= 2005 else [688]
    elif iso == "MNE":
        out = [] if t <= 2005 else [499]
    elif iso in ("BEL", "LUX"):
        out = [58] if t <= 1998 else ([56] if iso == "BEL" else [442])
    elif iso == "ZAF":
        out = [711] if t <= 1999 else [710]
    elif iso in SACU and t <= 1999:
        out = []
    elif iso == "SDN":
        out = [736] if t <= 2011 else [729]
    else:
        out = by_iso.get(iso, [])
    return [c for c in out if c in present.get(t, set())]


def countries(raw: Path, tariff: Path) -> dict:
    """countries.parquet: (kind, code, t) -> baci; kind 'num' (TRAINS numeric code) or 'iso'
    (TRAINS reporter ISO3). EUN expands to the members in t."""
    import polars as pl

    with zipfile.ZipFile(raw / "baci" / f"BACI_HS92_{RELEASE}.zip") as z:
        cc = pl.read_csv(io.BytesIO(z.read(f"country_codes_{RELEASE}.csv")), infer_schema_length=0)
    by_iso: dict[str, list[int]] = {}
    for code, iso in cc.select(pl.col("country_code").cast(pl.Int32), "country_iso3").iter_rows():
        if iso:
            by_iso.setdefault(iso, []).append(code)
    f = pl.scan_parquet(tariff / "flows" / "y*.parquet")
    pres = pl.concat([f.select("t", c="i"), f.select("t", c="j")]).unique().collect()
    present: dict[int, set[int]] = {}
    for t, c in pres.iter_rows():
        present.setdefault(t, set()).add(c)
    ac = _xls(raw / "wits_trains" / "AllCountries.xls")
    num_iso = {n: iso for n, iso in ((_int(c), i) for c, i in zip(ac["CountryCode"], ac["ISO3"])) if n is not None}
    for n, iso in NUM_ISO.items():
        num_iso.setdefault(n, iso)
    reps = (pl.concat([pl.scan_parquet(tariff / "trains" / f"{k}.parquet").select("reporter_iso3") for k in ("mfn", "pref")])
            .unique().collect()["reporter_iso3"].to_list())  # fmt: skip

    def expand(iso: str, t: int) -> list[int]:
        iso = ISO_ALIAS.get(iso, iso)
        if iso == "EUN":
            return sorted({b for m in eu_members(t) for b in baci_codes(m, t, by_iso, present)})
        return baci_codes(iso, t, by_iso, present)

    rows = []
    for t in YEARS:
        for n, iso in num_iso.items():
            rows += [("num", str(n), iso, t, b) for b in expand(iso, t)]
        for iso in reps:
            rows += [("iso", iso, iso, t, b) for b in expand(iso, t)]
    xw = pl.DataFrame(rows, schema={"kind": pl.Utf8, "code": pl.Utf8, "iso3": pl.Utf8, "t": pl.Int16, "baci": pl.Int16},
                      orient="row")  # fmt: skip
    xw.write_parquet(tariff / "countries.parquet")
    nomatch = sorted(set(reps) - set(xw.filter(pl.col("kind") == "iso")["code"]))
    return {"rows": xw.height, "reporters_with_no_baci_code": nomatch}


LIVE_GROUPS = "3229619_E549F290-A.zip"  # WITS live Preference Beneficiaries table, 2026-11-29


def groups(raw: Path):
    """Beneficiaries -> (group, member numeric code). The live WITS table (sources item 23) where
    it lists the group, else the 2026-11-22 Reference Data list (42 older groups only it has)."""
    import polars as pl

    def frame(be):
        return pl.DataFrame({"group": be["RegionCode"], "member": [_int(p) for p in be["Partner"]]}).drop_nulls()

    old = frame(_xls(raw / "wits_trains" / "TRAINSPreferenceBenficiaries.xls"))
    with zipfile.ZipFile(raw / "wits_trains" / LIVE_GROUPS) as z:
        (name,) = [n for n in z.namelist() if n.endswith("_pref.csv")]
        live = frame(pl.read_csv(io.BytesIO(z.read(name)), infer_schema=False, encoding="utf8-lossy"))
    return pl.concat([live, old.filter(~pl.col("group").is_in(live["group"].unique().to_list()))]).unique()


def carry_map(tariff: Path):
    """(nomen, hs6) -> (edition, k) along chains, for every edition >= nomen."""
    import polars as pl

    ch = pl.read_parquet(tariff / "chains.parquet")
    a = ch.select(nomen="edition", hs6="hs6", chain="chain")
    b = ch.select(edition="edition", chain="chain", k="k")
    return a.join(b, on="chain").filter(pl.col("edition") >= pl.col("nomen")).select("nomen", "hs6", "edition", "k", "chain")


def _reporter_years(lf, t: int, e: int, eun_years: set[int]):
    """Keep one nomenclature per reporter-year (the newest <= the edition in force; newer ones
    dropped) and drop EU members' own files in years EUN covers them."""
    import polars as pl

    lf = lf.filter((pl.col("t") == t) & (pl.col("nomen") <= e))
    best = lf.group_by("reporter_iso3").agg(nomen=pl.col("nomen").max())
    lf = lf.join(best, on=["reporter_iso3", "nomen"], how="semi")
    if t in eun_years:
        drop = eu_members(t) + ["ROM", "BLX"]  # TRAINS's ISO3s for Romania, Belgium-Luxembourg
        lf = lf.filter(~pl.col("reporter_iso3").is_in(drop) | (pl.col("reporter_iso3") == "EUN"))
    return lf.filter(~pl.col("reporter_iso3").is_in(["LIE", "KSV"]))  # LIE: CHE's tariff; KSV: not in BACI


def year(t: int, raw: str, tariff: str, threads: int) -> dict:
    os.environ["POLARS_MAX_THREADS"] = str(threads)
    import polars as pl

    t0 = time.time()
    raw, tariff = Path(raw), Path(tariff)
    e = in_force(t)
    out = tariff / "panel"
    s: dict = {"t": t, "edition": e}
    xw = pl.read_parquet(tariff / "countries.parquet").filter(pl.col("t") == t)
    rep = xw.filter(pl.col("kind") == "iso").select(reporter_iso3="code", j="baci")
    num = xw.filter(pl.col("kind") == "num").select(member="code", i="baci")
    eu = set(xw.filter((pl.col("kind") == "iso") & (pl.col("code") == "EUN"))["baci"].to_list())
    cm = carry_map(tariff).filter(pl.col("edition") == e).select("nomen", "hs6", "k")
    mfn_all = pl.scan_parquet(tariff / "trains" / "mfn.parquet")
    eun_years = set(mfn_all.filter(pl.col("reporter_iso3") == "EUN").select("t").unique().collect()["t"].to_list())

    # ---- MFN: (j, k) ----
    m = _reporter_years(mfn_all, t, e, eun_years).collect()
    s["mfn_rows"] = m.height
    m = m.join(cm, on=["nomen", "hs6"], how="left")
    s["mfn_rows_not_carried"] = int(m["k"].null_count())
    m = m.filter(pl.col("k").is_not_null()).with_columns(lag=(e - pl.col("nomen")).cast(pl.Int8))
    m = m.join(rep, on="reporter_iso3")
    m = m.select("j", "k", mfn="avg", min_rate="min_rate", max_rate="max_rate", n_na="n_na", n_lines="n_lines", lag="lag")
    # two TRAINS reporters for one BACI importer (Sudan 2020-21: SDN/736 and SUD/729, identical files):
    # keep one copy when the rates agree
    conflict = m.group_by("j", "k").agg(pl.col("mfn").n_unique()).filter(pl.col("mfn") > 1).height
    if conflict:
        raise RuntimeError(f"{t}: {conflict} MFN (j, k) with two different rates")
    n0 = m.height
    m = m.unique(["j", "k"], keep="first", maintain_order=True)
    s["mfn_duplicate_reporter_rows"] = n0 - m.height
    (out / "mfn").mkdir(parents=True, exist_ok=True)
    m.write_parquet(out / "mfn" / f"y{t}.parquet")

    # ---- preferential: (j, i, k) ----
    p = _reporter_years(pl.scan_parquet(tariff / "trains" / "pref.parquet"), t, e, eun_years).collect()
    s["pref_rows"] = p.height
    p = p.join(cm, on=["nomen", "hs6"], how="left")
    s["pref_rows_not_carried"] = int(p["k"].null_count())
    p = p.filter(pl.col("k").is_not_null() & (pl.col("partner") != "")).with_row_index("rid")
    g = groups(raw)
    known = set(g["group"].to_list())
    isnum = pl.col("partner").str.contains(r"^\d+$")
    unk = p.filter(~isnum & ~pl.col("partner").is_in(list(known)))
    s["pref_rows_unknown_group"] = unk.height
    # EU groups: replace their EU states by the members in t
    ac_iso = pl.read_parquet(tariff / "countries.parquet").filter(pl.col("kind") == "num").select("code", "iso3").unique()
    eu_ever = set(EU_JOIN) | {"ROM", "BLX"}
    eu15 = {c for c, y in EU_JOIN.items() if y <= 1995} | {"BLX"}
    gi = g.with_columns(code=pl.col("member").cast(pl.Utf8)).join(ac_iso, on="code", how="left")
    gi = gi.with_columns(is_eu=(pl.col("iso3").is_in(list(eu_ever)) | (pl.col("code") == "918")).fill_null(False),
                         is_eu15=pl.col("iso3").is_in(list(eu15)).fill_null(False))  # fmt: skip
    eu_groups = (gi.group_by("group").agg(n=pl.col("is_eu15").sum(), other=(~pl.col("is_eu")).sum())
                 .filter((pl.col("n") >= EU_GROUP_MIN) & (pl.col("other") <= EU_GROUP_MAX_OTHER))["group"].to_list())  # fmt: skip
    s["eu_groups"] = sorted(eu_groups)
    mem = gi.filter(~(pl.col("group").is_in(eu_groups) & pl.col("is_eu"))).select("group", member="code")
    mem = pl.concat([mem, pl.DataFrame({"group": eu_groups, "member": ["918"] * len(eu_groups)})]).unique()
    direct = p.filter(isnum).with_columns(member=pl.col("partner").cast(pl.Int32).cast(pl.Utf8), via=pl.lit(None, pl.Utf8))
    grp = (p.filter(~isnum).join(mem, left_on="partner", right_on="group")
           .with_columns(via=pl.col("partner")))  # fmt: skip
    x = pl.concat([direct, grp], how="diagonal_relaxed").join(num, on="member")  # 918 -> the EU members in t
    x = x.join(rep, on="reporter_iso3").filter(pl.col("i") != pl.col("j"))
    # ExcludedFrom: the country's own row replaces the group's for that country
    exc = x.filter(pl.col("excluded").is_not_null()).select("j", "i", "k", via="excluded").unique()
    s["pref_group_rows_replaced_by_exclusion"] = x.join(exc, on=["j", "i", "k", "via"], how="semi").height
    x = x.join(exc, on=["j", "i", "k", "via"], how="anti").filter(pl.col("avg").is_not_null())
    pr = (x.sort("avg").group_by("j", "i", "k")
          .agg(pref=pl.col("avg").first(), min_rate=pl.col("min_rate").first(), max_rate=pl.col("max_rate").first(),
               n_regimes=pl.len().cast(pl.Int16)))  # fmt: skip
    (out / "pref").mkdir(parents=True, exist_ok=True)
    pr.write_parquet(out / "pref" / f"y{t}.parquet")
    s["pref_cells"] = pr.height
    s["pref_cells_several_regimes"] = int((pr["n_regimes"] > 1).sum())
    unk_jk = unk.join(rep, on="reporter_iso3").select("j", "k").unique().with_columns(unknown_group=pl.lit(True))

    # ---- flows: in force + filled from the previous edition ----
    fl = pl.read_parquet(tariff / "flows" / f"y{t}.parquet").with_columns(filled=pl.lit(False))
    if e > 0:
        tag = EDITIONS[e - 1][0]
        with zipfile.ZipFile(raw / "baci" / f"BACI_{tag}_{RELEASE}.zip") as z:
            prev = pl.read_csv(io.BytesIO(z.read(f"BACI_{tag}_Y{t}_{RELEASE}.csv")),
                               schema={"t": pl.Int16, "i": pl.Int16, "j": pl.Int16, "k": pl.Int32, "v": pl.Float64,
                                       "q": pl.Float64}, null_values=["", "NA"])  # fmt: skip
        miss = prev.join(fl.select("i", "j").unique(), on=["i", "j"], how="anti")
        cp = carry_map(tariff).filter((pl.col("nomen") == e - 1) & (pl.col("edition") == e))
        cp = cp.select(kp=pl.col("hs6").cast(pl.Int32, strict=False), k="k")
        fill = miss.rename({"k": "kp"}).join(cp, on="kp", how="left")
        s["fill_pairs"] = miss.select(pl.struct("i", "j").n_unique()).item()
        s["fill_v_bn"] = round(miss["v"].sum() / 1e6, 2)
        s["fill_v_bn_not_carried"] = round(fill.filter(pl.col("k").is_null())["v"].sum() / 1e6, 2)
        fill = fill.filter(pl.col("k").is_not_null()).select("t", "i", "j", "k", "v", "q").with_columns(
            edition=pl.lit(e, pl.Int8), filled=pl.lit(True))
        fl = pl.concat([fl, fill])
        if fl.height != fl.select(pl.struct("i", "j", "k").n_unique()).item():
            raise RuntimeError(f"{t}: duplicate flow keys after the fill")
    s["flows"], s["flows_filled"] = fl.height, int(fl["filled"].sum())
    ch = pl.read_parquet(tariff / "chains.parquet").filter(pl.col("edition") == e).select("k", "chain")
    fl = fl.join(ch, on="k", how="left")

    pan = (fl.join(m.select("j", "k", "mfn", mn=pl.col("min_rate"), mx=pl.col("max_rate"), n_na="n_na", lag="lag"),
                   on=["j", "k"], how="left")
           .join(pr.select("j", "i", "k", "pref", pmn=pl.col("min_rate"), pmx=pl.col("max_rate")),
                 on=["j", "i", "k"], how="left")
           .join(unk_jk, on=["j", "k"], how="left"))  # fmt: skip
    intra = pl.col("i").is_in(list(eu)) & pl.col("j").is_in(list(eu))
    pan = pan.with_columns(intra_eu=intra, has_pref=pl.col("pref").is_not_null())
    pan = pan.with_columns(
        applied=pl.when("intra_eu").then(0.0).otherwise(pl.coalesce("pref", "mfn")),
        within=pl.when("intra_eu").then(False).when("has_pref").then(pl.col("pmn") != pl.col("pmx"))
        .otherwise(pl.col("mn") != pl.col("mx")),
        na_lines=pl.col("n_na") > 0,
        unknown_group=pl.col("unknown_group").fill_null(False) & ~pl.col("has_pref"),
        blp_drop=~pl.col("intra_eu") & ~pl.col("has_pref") & (pl.col("mfn") > 0),
        pref_gt_mfn=pl.col("pref") > pl.col("mfn"),
        lag=pl.col("lag").fill_null(-1),
    ).select("t", "i", "j", "k", "chain", "v", "q", "edition", "filled", "mfn", "pref", "applied", "has_pref",
             "intra_eu", "within", "na_lines", "unknown_group", "blp_drop", "pref_gt_mfn", "lag").sort("i", "j", "k")  # fmt: skip
    pan.write_parquet(out / f"y{t}.parquet", compression="zstd", statistics=True)
    v = pan["v"].sum()
    s.update(
        rows=pan.height,
        pct_v_applied=round(100 * pan.filter(pl.col("applied").is_not_null())["v"].sum() / v, 2),
        pct_v_pref=round(100 * pan.filter("has_pref")["v"].sum() / v, 2),
        pct_v_intra_eu=round(100 * pan.filter("intra_eu")["v"].sum() / v, 2),
        pct_v_no_mfn_file=round(100 * pan.filter(pl.col("lag") == -1)["v"].sum() / v, 2),
        pct_v_lagged=round(100 * pan.filter(pl.col("lag") > 0)["v"].sum() / v, 2),
        pct_v_unknown_group=round(100 * pan.filter("unknown_group")["v"].sum() / v, 2),
        pct_v_na_lines=round(100 * pan.filter(pl.col("na_lines").fill_null(False))["v"].sum() / v, 2),
        pref_gt_mfn_cells=int(pan["pref_gt_mfn"].fill_null(False).sum()),
        applied_mean=round(pan["applied"].mean() or 0, 3),
        sec=round(time.time() - t0, 1),
    )
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--tariff", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--years", type=int, nargs="*")
    a = ap.parse_args()
    t0 = time.time()
    summf = a.tariff / "panel_summary.json"
    summ = json.loads(summf.read_text()) if summf.exists() else {"years": {}}
    summ["countries"] = countries(a.raw, a.tariff)
    print("countries", json.dumps(summ["countries"]), flush=True)
    (a.tariff / "panel").mkdir(exist_ok=True)
    years = a.years or list(YEARS)
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(year, t, str(a.raw), str(a.tariff), a.threads) for t in years]
        for f in as_completed(futs):
            s = f.result()
            summ["years"][str(s["t"])] = s
            summf.write_text(json.dumps(summ, indent=1))
            print(time.strftime("%H:%M:%S"), json.dumps(s), flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
