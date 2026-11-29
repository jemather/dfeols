# SPDX-License-Identifier: GPL-3.0-or-later
"""D13 tariff panel, stage 2: product chains across HS editions (T3, docs/tariff_panel_plan.md §2).

A chain is one product tracked across HS editions: consecutive editions' codes share a chain
only through a one-to-one link; anywhere else a new chain starts (Boehm, Levchenko &
Pandalai-Nayar's rule; Ted 2026-11-29: links from the UNSD correlation tables, codes without
one kept as short chains).

Links per boundary (new edition -> previous):
  H1-H5  UNSD "Correlation and conversion tables" (raw/hs_correlation/*.xls[x]): every link
         labelled 1:1, 1:n, n:1 or n:n. One-to-one = every row of the new code is 1:1.
  H6     WCO Table I, HS 2022 -> HS 2017 (raw/hs_correlation/table-i_en.pdf, text from
         `pdftotext -layout`; WCO copyright, used here only to derive links). It lists the
         changed subheadings only; every other HS 2022 code is the same HS 2017 code. With no
         labels, a link is one-to-one when the new code has one source and that source one
         target. The same graph rule is checked against UNSD's labels on H1-H5 (summary).

Writes to --out (build/baci/tariff):
  chains.parquet  edition (Int8), k (Int32), hs6, chain (Int32), linked (Boolean: one-to-one to
                  the previous edition), chain_first_edition (Int8)
  links.parquet   edition (the new code's), new, old (hs6 strings), ex (Boolean), rel (label)
  chains_summary.json  per boundary: codes, one-to-one share, BLP Table A1, share of the first
                  in-force year's trade value on linked codes; the graph-rule check

    cd /srv/dfeols && .venv/bin/python -I repo/replication/baci/tariff_chains.py \
        --corr raw/hs_correlation --wco-text tmp/hs_corr/table-i_en.txt --out build/baci/tariff
    (tmp/hs_corr/table-i_en.txt: pdftotext -layout raw/hs_correlation/table-i_en.pdf <it>)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import polars as pl

UNSD = {1: "HS1996 to HS1992 - Correlation and conversion tables.xls",
        2: "HS2002 to HS1996 - Correlation and conversion tables.xls",
        3: "HS 2007 to HS 2002 Correlation and conversion tables.xls",
        4: "HS 2012 to HS 2007 Correlation and conversion tables.xls",
        5: "HS2017toHS2012ConversionAndCorrelationTables.xlsx"}  # fmt: skip
BLP_A1 = {1: 89.38, 2: 90.81, 3: 88.48, 4: 91.93, 5: 88.05}  # % of codes uniquely mapped, BLP Appendix Table A1
FIRST_YEAR = {1: 1996, 2: 2002, 3: 2007, 4: 2012, 5: 2017, 6: 2022}


def _hs6(x) -> str | None:
    s = str(x).strip().lstrip("'").replace(".", "")
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(6) if s.isdigit() and len(s) <= 6 else None


def unsd_links(path: Path) -> list[tuple[str, str, bool, str]]:
    if path.suffix == ".xls":
        import xlrd

        b = xlrd.open_workbook(str(path))
        sh = next(b.sheet_by_name(s) for s in b.sheet_names() if s.lower().startswith("corr"))
        rows = [[c.value for c in sh.row(r)] for r in range(sh.nrows)]
    else:
        import openpyxl

        b = openpyxl.load_workbook(path, read_only=True)
        ws = next(b[s] for s in b.sheetnames if s.lower().startswith("corr"))
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
    out = []
    for r in rows:
        if len(r) < 4:
            continue
        new, old = _hs6(r[0]), _hs6(r[2])
        rel = str(r[3] or "").strip().lstrip("'")
        if new and old and rel in ("1:1", "1:n", "n:1", "n:n"):
            out.append((new, old, str(r[1] or "").strip().lower().startswith("ex"), rel))
    return out


NEW = re.compile(r"^\s{0,12}(\d{4}\.\d{2})\s+(?:(ex)\s*)?(\d{4}\.\d{2})?")
CONT = re.compile(r"^\s{13,30}(?:(ex)\s*)?(\d{4}\.\d{2})")


def wco_links(text: str) -> tuple[list[tuple[str, str, bool]], set[str]]:
    """(new, old, ex) links of WCO Table I and the set of new codes it lists (some with no
    specific source, e.g. 8524.xx: "Applicable Chapters 84, 85, 90")."""
    links, listed, cur = [], set(), None
    for line in text.splitlines():
        m = NEW.match(line)
        if m:
            cur = m.group(1).replace(".", "")
            listed.add(cur)
            if m.group(3):
                links.append((cur, m.group(3).replace(".", ""), bool(m.group(2))))
            continue
        m = CONT.match(line)
        if m and cur:
            links.append((cur, m.group(2).replace(".", ""), bool(m.group(1))))
    return links, listed


def graph_rel(links: pl.DataFrame) -> pl.DataFrame:
    """Label each (new, old) link by degrees: 1:1 when the new code has one source and the
    source one target."""
    d = links.unique(["new", "old"])
    dn = d.group_by("new").agg(n_old=pl.len())
    do = d.group_by("old").agg(n_new=pl.len())
    d = d.join(dn, on="new").join(do, on="old")
    return d.with_columns(
        rel_graph=pl.when((pl.col("n_old") == 1) & (pl.col("n_new") == 1)).then(pl.lit("1:1"))
        .when(pl.col("n_old") == 1).then(pl.lit("n:1"))  # several new codes share the source (a split)
        .when(pl.col("n_new") == 1).then(pl.lit("1:n"))  # one new code from several sources (a merge)
        .otherwise(pl.lit("n:n"))
    )  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr", type=Path, required=True)
    ap.add_argument("--wco-text", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    prods = {e: pl.read_parquet(a.out / "products" / f"H{e}.parquet") for e in range(7)}
    codes = {e: set(p["hs6"].to_list()) for e, p in prods.items()}
    summ = {"boundaries": {}, "graph_rule_check": {}}

    frames = []
    for e, f in UNSD.items():
        L = pl.DataFrame(unsd_links(a.corr / f), schema=["new", "old", "ex", "rel"], orient="row")
        g = graph_rel(L.select("new", "old")).select("new", "old", "rel_graph")
        chk = L.unique(["new", "old"]).join(g, on=["new", "old"])
        # per new code: one-to-one by UNSD's labels vs by the graph rule
        per = chk.group_by("new").agg(u=(pl.col("rel") == "1:1").all(), g=(pl.col("rel_graph") == "1:1").all())
        summ["graph_rule_check"][f"H{e}"] = {"codes": per.height, "unsd_1to1": int(per["u"].sum()),
                                            "graph_1to1": int(per["g"].sum()),
                                            "disagree": int((per["u"] != per["g"]).sum())}  # fmt: skip
        frames.append(L.with_columns(edition=pl.lit(e, dtype=pl.Int8)))

    wl, listed = wco_links(a.wco_text.read_text())
    W = pl.DataFrame(wl, schema=["new", "old", "ex"], orient="row")
    same = sorted((codes[6] - listed) & codes[5])  # unchanged HS 2022 codes
    W = pl.concat([W, pl.DataFrame({"new": same, "old": same, "ex": [False] * len(same)})])
    W = W.join(graph_rel(W.select("new", "old")).select("new", "old", rel=pl.col("rel_graph")), on=["new", "old"])
    summ["wco"] = {"listed_new_codes": len(listed), "links_parsed": len(wl), "unchanged_codes": len(same),
                   "listed_not_in_H6": sorted(listed - codes[6]),
                   "sources_not_in_H5": sorted(set(W["old"]) - codes[5]),
                   "H6_codes_without_link": sorted(codes[6] - set(W["new"]))}  # fmt: skip
    frames.append(W.select("new", "old", "ex", "rel").with_columns(edition=pl.lit(6, dtype=pl.Int8)))
    links = pl.concat(frames).select("edition", "new", "old", "ex", "rel")
    links.write_parquet(a.out / "links.parquet")

    # one-to-one per new code; then chains edition by edition
    one = {e: dict(g.group_by("new").agg(old=pl.col("old").first(), ok=(pl.col("rel") == "1:1").all() & (pl.len() == 1))
                   .filter("ok").select("new", "old").iter_rows())
           for (e,), g in links.group_by("edition")}  # fmt: skip
    chain, nxt, rows = {}, 0, []
    for e in range(7):
        for c in sorted(codes[e]):
            old = one.get(e, {}).get(c)
            if e > 0 and old is not None and (e - 1, old) in chain:
                ch, linked, first = chain[(e - 1, old)][0], True, chain[(e - 1, old)][1]
            else:
                ch, linked, first, nxt = nxt, False, e, nxt + 1
            chain[(e, c)] = (ch, first)
            rows.append((e, c, ch, linked, first))
    ch = pl.DataFrame(rows, schema={"edition": pl.Int8, "hs6": pl.Utf8, "chain": pl.Int32, "linked": pl.Boolean,
                                    "chain_first_edition": pl.Int8}, orient="row")  # fmt: skip
    ch = ch.with_columns(k=pl.col("hs6").cast(pl.Int32, strict=False)).select(
        "edition", "k", "hs6", "chain", "linked", "chain_first_edition")
    ch.write_parquet(a.out / "chains.parquet")

    for e in range(1, 7):
        c = ch.filter(pl.col("edition") == e)
        y = FIRST_YEAR[e]
        v = (pl.scan_parquet(a.out / "flows" / f"y{y}.parquet").group_by("k").agg(v=pl.col("v").sum())
             .join(c.lazy().select("k", "linked"), on="k", how="left").collect())  # fmt: skip
        summ["boundaries"][f"H{e}"] = {
            "codes": c.height, "linked": int(c["linked"].sum()), "pct_linked": round(100 * c["linked"].mean(), 2),
            "blp_table_a1": BLP_A1.get(e), "value_year": y,
            "pct_value_on_linked": round(100 * v.filter(pl.col("linked").fill_null(False))["v"].sum() / v["v"].sum(), 2),
            "codes_traded_not_in_list": int(v["linked"].is_null().sum()),
        }  # fmt: skip
    summ["chains"] = int(ch["chain"].n_unique())
    summ["chains_spanning_all_editions"] = int(ch.filter(pl.col("edition") == 6)
                                               .filter(pl.col("chain_first_edition") == 0).height)  # fmt: skip
    (a.out / "chains_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
