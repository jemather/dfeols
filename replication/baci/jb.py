# SPDX-License-Identifier: GPL-3.0-or-later
"""D13 B2: Jean & Bureau (2015, CEPII WP 2015-09) with the full FE model they call intractable.

J&B estimate the elasticity of agri-food trade to RTA preference margins by a ratio of ratios
against control importers and exporters (their eq. 8, PPML, triplet FEs), because exporter-
product-year and importer-product-year FEs were out of reach (p. 4). Here the FEs are fitted:

    v ~ lm | i^chain^t + j^chain^t + i^j^chain,    lm = ln(1 + margin) = ln(1 + MFN) - lt

with lt = ln(1 + applied) from baci_tariff_v2 (WITS AHS, else preferential else MFN). MFN is
the importer's rate for the product and year, the same for every partner, so j^chain^t absorbs
it and b(lm) = -b(lt) on the same rows (fit J1lt checks this). Their sigma is b(lm).

Sample (docs/baci.md B2): HS chapters 01-24, 1998-2009, as J&B; the tariff runs' rules
(lt not null, spec_drop == False) plus mfn not null. RTA timing from the Larch dummies: entry =
a pair's first year with rta == 1 in 1995-2024; `first` = t is the entry year (J&B's "FTA's
first year" row; their "subsequent years" row is lm_later).

    build:  .venv/bin/python -I repo/replication/baci/jb.py build \
                --data 'outbox/baci_tariff_v2/data/*.parquet' --out build/baci/jb
    fit:    .venv/bin/python -I repo/replication/baci/jb.py fit --out build/baci/jb [--fits J1 ...]
                [--cluster ijc]
    variant: .venv/bin/python -I repo/replication/baci/jb.py variant --src build/baci/jb \
                --out build/baci/jb_rta --pairs rta
    covered: .venv/bin/python -I repo/replication/baci/jb.py covered --dir build/baci/jb_all

Variants (Ted 2026-12-06: both of each; cluster by triplet ijc as J&B):
    pairs   all pairs (the build), or `rta`: pairs with rta == 1 in some year of the sample
            (6,645 pairs, 8.35M rows), so their pre-RTA years stay in
    margin  lm (every preference, GSP included), or lm_rta = lm where rta == 1, else 0 (J&B
            count only RTA preferences); fits J1r, J2r, J3r
Ted 2026-12-07: also J&B's own 74 agreements ("the covered ones"), and SEs both by pair and by
triplet, as the fixest reference reports:
    covered lm_jb = lm for a pair of one of their agreements from their entry year on, else 0
            (`covered --dir`, which adds the columns in place); fits J1c, J2c, J3c

Fits (CRV1 by pair; J&B cluster by triplet, also reported where dfeols gives it):
    J1    fepois v ~ lm
    J1lt  fepois v ~ lt                       (b = -b(J1))
    J2    fepois v ~ lm_first + lm_later      (J&B Table 2 rows)
    J3    OLS pos ~ lm                        (extensive margin, LPM, J&B eq. 9 with all three FEs)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import polars as pl

FE = "i^chain^t + j^chain^t + i^j^chain"
FES = ["i^chain^t", "j^chain^t", "i^j^chain"]
FITS = {
    "J1": ("v ~ lm", "poisson"),
    "J1lt": ("v ~ lt", "poisson"),
    "J2": ("v ~ lm_first + lm_later", "poisson"),
    "J3": ("pos ~ lm", "ols"),
    "J1r": ("v ~ lm_rta", "poisson"),
    "J2r": ("v ~ lm_rta_first + lm_rta_later", "poisson"),
    "J3r": ("pos ~ lm_rta", "ols"),
    "J1c": ("v ~ lm_jb", "poisson"),
    "J2c": ("v ~ lm_jb_first + lm_jb_later", "poisson"),
    "J3c": ("pos ~ lm_jb", "ols"),
}
# J&B Table 2 (PPML, benchmark col 1) and the extensive margin (0.05 pp per 1% margin, p. 17)
JB = {"first": (2.22, 1.27), "later": (3.71, 1.16), "N": 80_641, "panels": 10_703}
# J&B Appendix 1 (p. 27): the 74 agreements they cover, with the year of entry into force.
# EUN: the EU's members in each year (J&B write EU27); SACU: South Africa and its 4 partners.
JB_RTAS = """ARG BOL 1997; ARG CHL 1996; ARG COL 2005; ARG ECU 2005; ARG PER 2005; ARG VEN 2005;
AUS CHL 2009; AUS SGP 2003; AUS THA 2005; AUS USA 2005; BOL BRA 1997; BOL MEX 1995; BOL PRY 1997;
BOL URY 1997; BRA CHL 1996; BRA COL 2005; BRA ECU 2005; BRA PER 2005; BRA VEN 2005; BRN CHL 2006;
CAN CHL 1997; CAN CRI 2002; CAN MEX 1994; CAN PER 2009; CHL CHN 2006; CHL CRI 2002; CHL SLV 2002;
CHL ISL 2004; CHL KOR 2004; CHL MEX 1999; CHL NZL 2006; CHL NOR 2004; CHL PRY 1996; CHL PER 1998;
CHL SGP 2006; CHL CHE 2004; CHL URY 1996; CHL USA 2004; CHN NZL 2008; COL PRY 2005; COL URY 2005;
CRI MEX 1995; CRI USA 2006; DOM USA 2006; ECU PRY 2005; ECU URY 2005; SLV MEX 2001; SLV USA 2006;
EUN CHL 2003; EUN EGY 2004; EUN SACU 2000; GTM MEX 2001; GTM USA 2006; HND MEX 2001; HND USA 2006;
JPN MEX 2005; JPN THA 2007; KOR SGP 2006; MEX NIC 1998; MEX URY 2004; MEX USA 1994; MAR USA 2006;
NZL SGP 2001; NZL THA 2005; NIC USA 2006; PAN SGP 2006; PRY PER 2005; PRY VEN 2005; PER THA 2003;
PER URY 2005; PER USA 2009; SGP USA 2004; TUR EGY 2004; URY VEN 2005"""
JB_GROUPS = {"SACU": ("ZAF", "BWA", "LSO", "NAM", "SWZ")}


def build(data: str, out: Path, years: tuple[int, int], chapters: tuple[int, int]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    lf = pl.scan_parquet(data)
    entry = (
        lf.filter(pl.col("rta") == 1).group_by("pair").agg(pl.col("t").min().alias("rta_entry"))
    )
    s = (
        lf.filter(
            pl.col("t").is_between(*years)
            & (pl.col("k") // 10000).is_between(*chapters)
            & pl.col("lt").is_not_null()
            & pl.col("mfn").is_not_null()
            & ~pl.col("spec_drop")
        )
        .join(entry, on="pair", how="left")
        .with_columns(
            lm=(pl.col("mfn") / 100).log1p() - pl.col("lt"),
            first=(pl.col("t") == pl.col("rta_entry")).fill_null(False),
            ijc=pl.col("pair").cast(pl.Int64) * 10_000 + pl.col("chain"),
        )
        .with_columns(
            lm_first=pl.col("lm") * pl.col("first").cast(pl.Float64),
            lm_later=pl.col("lm") * (~pl.col("first")).cast(pl.Float64),
        )
        .select("t", "i", "j", "chain", "k", "pair", "ijc", "v", "pos", "lt", "lm", "lm_first", "lm_later",
                "first", "rta", "rta_entry", "mfn", "applied", "has_pref", "intra_eu")  # fmt: skip
        .sort("chain", "i", "j", "t")
    )
    pq = out / "sample.parquet"
    s.sink_parquet(pq)
    d = pl.scan_parquet(pq)
    st = d.select(
        pl.len().alias("rows"),
        pl.col("pos").cast(pl.Int64).sum().alias("positive"),
        pl.col("chain").n_unique().alias("chains"),
        pl.col("pair").n_unique().alias("pairs"),
        pl.struct("i", "chain", "t").n_unique().alias("i^chain^t"),
        pl.struct("j", "chain", "t").n_unique().alias("j^chain^t"),
        pl.col("ijc").n_unique().alias("i^j^chain"),
        (pl.col("lm").abs() > 1e-12).sum().alias("lm_nonzero"),
        (pl.col("lm") < -1e-12).sum().alias("lm_negative"),
        pl.col("first").sum().alias("first_year_rows"),
        pl.col("lm").mean().alias("lm_mean"),
        pl.col("lm").max().alias("lm_max"),
    ).collect(engine="streaming").to_dicts()[0]
    # CSV for the fixest reference (valiant's R has no Parquet reader)
    d.select("t", "i", "j", "chain", "pair", "ijc", "v", "pos", "lt", "lm", "lm_first", "lm_later").sink_csv(
        out / "sample.csv"
    )
    st.update(years=years, chapters=chapters, data=data)
    (out / "build.json").write_text(json.dumps(st, indent=1, default=str))
    return st


def variant(src: Path, out: Path, pairs: str) -> dict:
    """Copy the build's sample with the lm_rta columns, optionally only pairs ever in an RTA."""
    out.mkdir(parents=True, exist_ok=True)
    lf = pl.scan_parquet(src / "sample.parquet")
    if pairs == "rta":
        lf = lf.join(lf.filter(pl.col("rta") == 1).select("pair").unique(), on="pair", how="semi")
    in_rta = (pl.col("rta") == 1).fill_null(False).cast(pl.Float64)
    lf = lf.with_columns(lm_rta=pl.col("lm") * in_rta).with_columns(
        lm_rta_first=pl.col("lm_rta") * pl.col("first").cast(pl.Float64),
        lm_rta_later=pl.col("lm_rta") * (~pl.col("first")).cast(pl.Float64),
    )
    lf.sort("chain", "i", "j", "t").sink_parquet(out / "sample.parquet")
    st = pl.scan_parquet(out / "sample.parquet").select(
        pl.len().alias("rows"),
        pl.col("pos").cast(pl.Int64).sum().alias("positive"),
        pl.col("pair").n_unique().alias("pairs"),
        (pl.col("lm_rta").abs() > 1e-12).sum().alias("lm_rta_nonzero"),
        (pl.col("lm").abs() > 1e-12).sum().alias("lm_nonzero"),
    ).collect(engine="streaming").to_dicts()[0]
    st.update(src=str(src), pair_rule=pairs)
    (out / "build.json").write_text(json.dumps(st, indent=1, default=str))
    return st


def jb_pairs(countries: Path) -> pl.DataFrame:
    """(i, j, t, jb_entry) for every year 1995-2024 of a J&B agreement's country pairs, both
    directions, from the tariff build's crosswalk (TRAINS numeric kind: iso3, t -> BACI code)."""
    xw = pl.read_parquet(countries).filter(pl.col("kind") == "num").select("iso3", "t", "baci").unique()
    ags = [a.split() for a in JB_RTAS.replace("\n", " ").split(";")]
    assert len(ags) == 74, len(ags)
    rows = [(x, y, int(e)) for a, b, e in ags for x in JB_GROUPS.get(a, (a,)) for y in JB_GROUPS.get(b, (b,))]
    ag = pl.DataFrame(rows, schema={"a": pl.Utf8, "b": pl.Utf8, "jb_entry": pl.Int16}, orient="row")
    m =(ag.join(xw.rename({"iso3": "a", "baci": "i"}), on="a")
           .join(xw.rename({"iso3": "b", "baci": "j"}), on=["b", "t"]))  # fmt: skip
    m = pl.concat([m.select("i", "j", "t", "jb_entry"), m.select(i="j", j="i", t="t", jb_entry="jb_entry")])
    # a pair in two listed agreements (none expected) keeps the earlier entry
    return m.group_by("i", "j", "t").agg(pl.col("jb_entry").min())


def covered(d: Path, countries: Path) -> dict:
    """Add J&B's covered-agreement margin to d/sample.parquet (rewritten in place): lm_jb = lm
    for a pair of one of their 74 agreements from its entry year on (their dates), else 0;
    lm_jb_first / lm_jb_later split it at the entry year as J&B's Table 2."""
    jp = jb_pairs(countries)
    pq = d / "sample.parquet"
    lf = pl.scan_parquet(pq)
    sch = lf.collect_schema()
    jp = jp.with_columns(*(pl.col(c).cast(sch[c]) for c in ("i", "j", "t")))
    lf = lf.drop([c for c in ("jb_entry", "lm_jb", "lm_jb_first", "lm_jb_later") if c in sch])
    on = (pl.col("t") >= pl.col("jb_entry")).fill_null(False)
    first = (pl.col("t") == pl.col("jb_entry")).fill_null(False)
    tmp = d / "sample.parquet.tmp"
    (lf.join(jp.lazy(), on=["i", "j", "t"], how="left")
       .with_columns(lm_jb=pl.col("lm") * on.cast(pl.Float64))
       .with_columns(lm_jb_first=pl.col("lm_jb") * first.cast(pl.Float64),
                     lm_jb_later=pl.col("lm_jb") * (~first).cast(pl.Float64))
       .sink_parquet(tmp))  # fmt: skip
    tmp.replace(pq)
    s = pl.scan_parquet(pq)
    st = s.select(
        pl.len().alias("rows"),
        pl.col("jb_entry").is_not_null().sum().alias("jb_pair_rows"),
        (pl.col("t") >= pl.col("jb_entry")).fill_null(False).sum().alias("jb_in_force_rows"),
        (pl.col("lm_jb").abs() > 1e-12).sum().alias("lm_jb_nonzero"),
        (pl.col("lm_jb_first").abs() > 1e-12).sum().alias("lm_jb_first_nonzero"),
        pl.col("pair").filter(pl.col("jb_entry").is_not_null()).n_unique().alias("jb_pairs"),
        (pl.col("jb_entry").is_not_null() & (pl.col("rta") != 1)).sum().alias("jb_rows_larch_rta_0"),
    ).collect(engine="streaming").to_dicts()[0]
    bj = json.loads((d / "build.json").read_text()) if (d / "build.json").exists() else {}
    bj["covered"] = {**st, "countries": str(countries), "agreements": 74}
    (d / "build.json").write_text(json.dumps(bj, indent=1, default=str))
    return st


def fit(out: Path, names: list[str], workers: int, cores: int, memory: str, reprep: bool,
        cluster: str = "pair", separation: str = "groups", tag: str = "") -> None:  # fmt: skip
    import dfeols

    res_path = out / "fits.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {"fits": {}}
    res.update(dfeols_version=dfeols.__version__, fe=FE, jb=JB)
    ex = dfeols.executor("local", cores=cores, max_workers=workers, min_workers=workers, memory=memory)
    shards = out / "shards"
    t0 = time.time()
    if reprep or not (shards / "dfeols_meta.json").exists():
        ds = dfeols.prep(str(out / "sample.parquet"), shard_dir=shards, partition="chain", fixed_effects=FES,
                         clusters=["pair", "ijc"], target_rows=2_000_000, overwrite=True)  # fmt: skip
        print(f"prep {time.time() - t0:.0f} s", flush=True)
    else:
        ds = dfeols.Dataset.open(str(shards))
    for name in names:
        f, fam = FITS[name]
        t1 = time.time()
        wd = str(out / "runs" / f"{name}{tag}")
        if fam == "poisson":
            r = dfeols.fit_glm(ds, f"{f} | {FE}", family="poisson", cluster=cluster, executor=ex, workdir=wd,
                               separation="lp" if separation == "lp" else True,
                               tol=1e-8, fe_tol=1e-6)  # fmt: skip
        else:
            r = dfeols.fit(ds, f"{f} | {FE}", cluster=cluster, executor=ex, workdir=wd, label=f"jb {name}")
        tb = r.tidy()
        rec = {"formula": f"{f} | {FE}", "family": fam, "N": int(r.N),
               "b": {k: float(v) for k, v in tb["Estimate"].items()},
               "cluster": cluster, "se": {k: float(v) for k, v in tb["Std. Error"].items()},
               "clusters": r.G, "sec": round(time.time() - t1, 1)}  # fmt: skip
        g = r.options.get("glm")
        if g:
            rec.update(converged=g["converged"], iterations=g["iterations"], deviance=g["deviance"],
                       stopped_by=g.get("stopped_by"), lp_separated_rows=g.get("lp_separated_rows"))
        res["fits"][(name if cluster == "pair" else f"{name}_{cluster}") + tag] = rec
        res_path.write_text(json.dumps(res, indent=1, default=str))
        print(name, json.dumps(rec), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--years", type=int, nargs=2, default=[1998, 2009])
    b.add_argument("--chapters", type=int, nargs=2, default=[1, 24])
    f = sub.add_parser("fit")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--fits", nargs="+", default=list(FITS), choices=list(FITS))
    f.add_argument("--workers", type=int, default=6)
    f.add_argument("--cores", type=int, default=2)
    f.add_argument("--memory", default="12GB")
    f.add_argument("--reprep", action="store_true")
    f.add_argument("--cluster", default="pair", choices=["pair", "ijc"])
    f.add_argument("--separation", default="groups", choices=["groups", "lp"])
    f.add_argument("--tag", default="", help="suffix for the fits' keys and run folders")
    v = sub.add_parser("variant")
    v.add_argument("--src", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--pairs", default="all", choices=["all", "rta"])
    c = sub.add_parser("covered")
    c.add_argument("--dir", type=Path, required=True)
    c.add_argument("--countries", type=Path, default=Path("build/baci/tariff/countries.parquet"))
    a = ap.parse_args()
    if a.cmd == "build":
        print(json.dumps(build(a.data, a.out, tuple(a.years), tuple(a.chapters)), indent=1, default=str))
    elif a.cmd == "covered":
        print(json.dumps(covered(a.dir, a.countries), indent=1, default=str))
    elif a.cmd == "variant":
        print(json.dumps(variant(a.src, a.out, a.pairs), indent=1, default=str))
    else:
        fit(a.out, a.fits, a.workers, a.cores, a.memory, a.reprep, a.cluster, a.separation, a.tag)


if __name__ == "__main__":
    main()
