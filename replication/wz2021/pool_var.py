# SPDX-License-Identifier: GPL-3.0-or-later
"""D13: pool jobs/wz_var.sh chunks (build/wz2021/sim/var/*.json) over reps -> build/wz2021/sim/var/pooled.csv.

    .venv/bin/python repo/replication/wz2021/pool_var.py
"""
import glob
import json
import polars as pl
rows=[]
for f in sorted(glob.glob('build/wz2021/sim/var/*.json')):
    d=json.load(open(f)); tag=f.split('/')[-1].split('_s')[0]
    for r in d['reps']: r['grid']=tag; rows.append(r)
df=pl.DataFrame(rows)
z=1.96
b=pl.col('b'); bj=pl.col('b_jack'); ba=pl.col('b_analytic'); s=pl.col('se_pairprod'); c=pl.col('se_corr')
out=(df.group_by(['grid','dgp','N','P']).agg(
    reps=pl.len(), bias100=(b.mean()-1)*100, sd100=b.std()*100,
    se_sd=s.mean()/b.std(), cse_sd=c.mean()/b.std(), ratio=(c/s).mean(),
    cover=((b-1).abs()<=z*s).mean(), cover_cse=((b-1).abs()<=z*c).mean(),
    jack=((bj-1).abs()<=z*s).mean(), jack_cse=((bj-1).abs()<=z*c).mean(),
    an=((ba-1).abs()<=z*s).mean(), an_cse=((ba-1).abs()<=z*c).mean(),
    an_cse_sd=c.mean()/ba.std(), nan_c=c.is_nan().sum()+c.is_null().sum(),
).sort(['grid','dgp','N','P']))
pl.Config.set_tbl_rows(100); pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250); pl.Config.set_float_precision(3)
print(out)
out.write_csv('build/wz2021/sim/var/pooled.csv')
