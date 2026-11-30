# ZTF photometric calibration: an astrophysics scale test

Status: dialled in on one sky partition (24M detections); middle step, HEALPix base pixel 6
(6.4B rows), fitted on OSCER 2026-11-30 (results below). Full release not run. Gaia DR4 (epoch photometry for all sources, expected around December 2026)
is the follow-on dataset with the same structure.

## The model

Each detection's catalogue magnitude is a star's brightness plus the zero-point of the exposure
(per CCD quadrant), minus the colour term the catalogue leaves out:

    mag_it = m_i + zp_t - clrcoeff_t * (g - r)_i + e_it

so `mag ~ cc_gr | objectid + expid`, with `cc_gr = clrcoeff * gr`, should give **-1** on `cc_gr`.
This is ubercalibration (Padmanabhan et al. 2008): two high-cardinality crossed FEs (objects x
exposures) linked by a sparse, uneven graph.

`clrcoeff` is fitted per quadrant-exposure, so OLS is attenuated by its fitting noise (its
within-quadrant sd is 0.049, but its correlation with the other quadrants of the same visit is only
0.11). The IV specs instrument `cc_gr` with `z_gr`: the mean clrcoeff of the *other* quadrants in
the same visit (same atmosphere, independent fitting errors), times g - r.

## Data

ZTF DR24 light curves, IRSA's HATS copy on AWS open data (`s3://ipac-irsa-ztf/ztf/enhanced/dr24/lc/hats/`,
us-east-1, public, also over HTTPS): 5.4e9 light curves (one per object x filter), 8.4 TB, 12,485
HEALPix partitions. Rough size of the full release: ~4e11 detections before cuts (the dial-in
partition holds 34M detections and is about average).

Cite DOI [10.26131/IRSA598](https://www.ipac.caltech.edu/doi/10.26131/IRSA598) and follow the
[ZTF](https://irsa.ipac.caltech.edu/Missions/ztf.html) and [IRSA](https://irsa.ipac.caltech.edu/ack.html)
acknowledgement guidelines and [registry.opendata.aws/ztf](https://registry.opendata.aws/ztf/).

## Running it

    python -I repo/replication/ztf/stage.py --raw raw/ztf/dr24 --out build/ztf/stage --npix 3/385   # flatten
    python -I repo/replication/ztf/build.py --stage build/ztf/stage --out build/ztf/analysis --workers 4
    python -I repo/replication/ztf/fit.py --data 'build/ztf/analysis/data/*.parquet' --root build/ztf
    python -I repo/replication/ztf/fit.py ... --partition objectid                   # sharding check
    python -I repo/replication/ztf/pyfixest_check.py --data 'build/ztf/analysis/data/*.parquet' --root build/ztf/check

`stage.py` downloads nothing: the partitions must already be in `raw/ztf/dr24/` at the bucket's
`Norder=/Dir=/Npix=` layout (URLs and copy commands in `docs/sources/ztf.md` of the data-build
project). `--all --workers K` stages every partition found there. `fit.py --profile <site>` runs on a
cluster; `--only S1,S8` picks specs. `jobs/ztf_dial_in.sh` runs the fits and checks below. See the
docstrings for the steps and the checks each prints.

## Dial-in results (partition Norder=3 Npix=385; RA ~186, Dec ~-28)

Build: 33.9M detections; 12,603 quadrant-exposures (no object twice in one; hmjd spread within an
exposure at most 10.4 s; 3 ambiguous time gaps); 27.3M good detections; 213k g/r pairs. Analysis
sample: 24,362,418 rows, 421,388 objects, 9,393 exposures, 754 visits.

The results below use the first exposure and visit definitions (hmjd gaps of 22 s and 3 min). The
observation-time definitions adopted 2026-11-28 (see below) give the same exposures and rows here,
but 757 visits (1,168 before the sample cuts, was 1,164), which changes `z_gr` on 9,828 rows (0.04%).

| Spec | Formula (`FE = objectid + expid`) | `cc_gr` (SE) | `airmass:gr` (SE) | s |
|---|---|---|---|---|
| S1 OLS | `mag ~ cc_gr \| FE`, CRV objectid | -0.5677 (0.0074) | | 67 |
| S2 + 2nd-order extinction | `mag ~ cc_gr + airmass:gr \| FE` | -0.5688 (0.0074) | 0.0260 (0.0007) | 81 |
| S3 weighted, 2-way CRV | S2, `weights=w`, CRV objectid+expid | -0.6922 (0.0129) | -0.0021 (0.0009) | 95 |
| S4 object x season | S2 with `objectid^season + expid` | -0.6180 (0.0078) | 0.0277 (0.0007) | 87 |
| S5 bright stars | S2, `subset="mobj < 17"` | -0.5449 (0.0075) | 0.0009 (0.0004) | 13 |
| S6 first stage | `cc_gr ~ z_gr \| FE`, CRV objectid+visit | `z_gr` 0.841 (0.020), t = 43 | | 79 |
| S7 IV | `mag ~ airmass:gr \| FE \| cc_gr ~ z_gr` | -0.8900 (0.0842) | 0.0262 (0.0150) | 112 |
| **S8 IV, weighted** | S7, `weights=w` | **-1.0412 (0.0260)** | -0.0021 (0.0023) | 118 |
| S9 IV, object x season | S7 with `objectid^season + expid` | -1.0126 (0.0832) | 0.0295 (0.0131) | 119 |

S5 rules out noise in g - r as the cause of the OLS attenuation (bright stars are no closer to -1);
the instrument for clrcoeff's own noise moves it to -1.

All on one core, serial, 4 shards (`--partition fieldid`); 0.4-0.9M rows/s. First run in a cloud
session; reproduced on valiant 2026-11-27 (repo d25ef42, polars 2.0, pyfixest 0.60): every build count
and every estimate above to the printed digits (log `logs/ztf_dial_in_20261127_1529.log`).

Checks (valiant, 2026-11-27):

- **pyfixest**, field 222 (3,705,235 rows, 3,697,734 after singletons), S1-S3 and IV S7-S8:
  coefficients agree to <= 7e-15 relative, SEs to <= 1.1e-13. Two settings matter: pyfixest 0.60
  demeans to 1e-6 by default (tightened to 1e-13), and it keeps Float32 weights in lower precision
  (the weighted specs were ~1e-8 off until the columns were cast to float64).
- **pyfixest on base pixel 6**, fields 222, 571 and 1569 (19,903,734 rows; valiant 2026-11-30, log
  `logs/ztf_base6_pyfixest_20261130_0000.log`, repo 7a84675), dfeols on the path the OSCER base6 fits
  took (objectid shards, 40 of them; exposure FE, 13,180 levels, by CG with a pass per step and the
  Jacobi preconditioner: `--crossing-fe iterate --level-space-gb 0`): S1-S3 and S7-S8 agree to
  <= 7.9e-9 relative (coefficients) and <= 1.1e-9 (SEs), the CG tolerance (1e-8). pyfixest's S8 on
  these rows is -0.908 (0.042), S7 -0.269 (0.145): the gap from -1 is in the data, not dfeols.
  pyfixest peak 56 GB.
- **Sharding**, `--partition objectid` (13 shards; the exposure FE's 9,393 levels cross shards and are
  solved exactly in level space, CG converging in one step): S1-S9 equal `--partition fieldid` to
  <= 1.9e-14 relative, coefficients and SEs. (The cloud session's objectid log was from an earlier
  build, 24,700,431 rows, so it was not this comparison.)

## Base pixel 6 results (OSCER, 2026-11-30)

6,417,822,539 rows, 46,910,405 objects, 3,476,028 exposures, 83,523 visits (outbox
`ztf_base6_v1`). `--partition objectid`, dfeols 0efb588. The exposure FE crosses shards and is
solved by CG with the Jacobi preconditioner. `--partition fieldid` cannot run on 24 GB workers
(the largest field is 177M rows, ~47 GB), so the outbox README's fieldid command does not apply.

| Spec | `cc_gr` (SE) | s |
|---|---|---|
| S1 OLS | -0.3183 (0.0010) | 7,957 |
| S2 + 2nd-order extinction | -0.5911 (0.0010) | 12,449 |
| S3 weighted, 2-way CRV | -0.6473 (0.0188) | 20,926 |
| S4 object x season | -0.5982 (0.0011) | 5,960 |
| S5 bright stars | -0.4554 (0.0022) | 2,717 |
| S6 first stage | `z_gr` 0.9087 (0.0012) | 4,037 |
| S7 IV | -0.6554 (0.0108) | 4,214 |
| **S8 IV, weighted** | **-0.8508 (0.0090)** | 8,423 |
| S9 IV, object x season | -0.7150 (0.0110) | 8,710 |

(OSCER job 36513846, 3,209 shards. S1-S2 come from job 36494466, before its S3 was killed.)

Tool checks, both passed:

- **Sharding.** 3,209 vs 9,169 shards (`--target-rows` 2,000,000 vs 700,000; job 36513847). S1-S9
  agree to <= 1.6e-13 relative unweighted and <= 9.5e-11 weighted (S3, S8; CG tolerance).
- **pyfixest** on three of these fields (see Checks above): dfeols on this same path matches to <= 7.9e-9.

S8 is therefore -0.85, not -1, because of the data, not the tool. `diagnose.py` runs S8 variants
on 24 fields (197,433,436 rows; logs `ztf_base6_diagnose_20261130_0115.log` and `_0916.log`):

| Variant | `cc_gr` (SE) |
|---|---|
| S8 on the 24 fields | -0.900 (0.015) |
| + `airmass^2 * gr` | -0.898 (0.016) |
| `gr` by airmass quartile in place of `airmass:gr` | -0.905 (0.015) |
| within 1-mag `mobj` bins, < 15 ... 18-19 | -0.54, -0.50, -0.54, -0.57, -0.50 (SE ~0.015) |
| within `mobj` 19-20, >= 20 | -0.19 (0.03), -0.12 (0.04) |
| `objectid + expid^mbin` FEs | -0.504 (0.013) |
| per field (24 fits) | median -0.94, range -0.73 to -1.46; inverse-variance mean -0.89; I^2 = 0.77 |

- **Airmass.** Not the cause: neither airmass term moves S8.
- **Noise in g - r.** Not the cause for stars brighter than 19, which sit flat at about -0.53.
- **Brightness.** Within an exposure, comparing only stars of similar brightness gives -0.50
  (`expid^mbin`). The whole sample's -0.90 comes from comparing bright and faint stars.
- **Fields.** The gap shows up in most fields, not in a few bad ones. 9 of the 24 fields differ
  from -1 by more than 2 SE, 7 of them above -1.

These point to a colour error that depends on brightness, or to `gr` (ZTF's own median colours)
being on a different scale from the colours the calibration's `clrcoeff` was fitted against. We
stopped there: D15 is a test of dfeols (decision 2026-11-27).

Two dfeols bugs turned up and were fixed in 44142b7, both found when the per-field subset fits ran
in one workdir:

- The singleton masks were not keyed by the subset.
- The clustered-SE meat crashed on a shard the subset had emptied.

## Known issues / next steps

- This patch is far south (airmass >= 1.89), so `airmass:gr` is barely identified. Add a field
  near Dec +30 (e.g. a Norder=3 pixel there) to the dial-in set.
- Large between-field heterogeneity: field 222 alone gives OLS -0.27. Left alone: this is a
  validation dataset for dfeols, not a calibration study (decision 2026-11-27).
- Exposures and visits from observation time (decision 2026-11-28). On base pixel 6 the hmjd
  definitions broke: fields 525 and 526 take exposures 10-20 s apart, so the 22 s gap merged 4,457
  pairs of quadrant-exposures (mixed clrcoeff, 0.17% of detections), and the light-time correction
  varies across the focal plane by more than the gap between back-to-back exposures, so the 3 min
  visits chained up to ~220 telescope exposures (14.3% of detections in visits holding two
  exposures of one quadrant). `build.py` now removes that correction first (`obs_mjd`) and uses 5 s gaps for
  both. On base pixel 6: 4,502,947 quadrant-exposures, spread at most 0.9 s, no 2-10 s gaps,
  clrcoeff constant in every one; 105,852 visits, at most 64 quadrants (one focal plane), spread at
  most 1.1 s, never two exposures of one quadrant. The build stops if either check fails.
- g/r matching is within one partition, so objects at partition edges lose their partner.
- `build.py` runs out of core: the distinct (quadrant, hmjd) table with counts across all
  partitions (88k rows per 34M detections), then one partition at a time. On the dial-in partition
  it reproduces the in-memory build exactly except `cc_loo`/`z_gr`, now summed in float64 (they
  moved by <= 2.6e-7 relative; S8 unchanged to the printed digits).
- Middle step (decision 2026-11-27): HEALPix base pixel 6, 660 partitions, 11,362,937,471
  detections (RA ~135-225, Dec -42..+42; includes the dial-in pixel and northern fields), fitted
  on OSCER.
