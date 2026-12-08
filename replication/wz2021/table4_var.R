# SPDX-License-Identifier: GPL-3.0-or-later
# D13: check wz_var.R (W&Z eq. 13, bias-corrected variance) against W&Z Table 4's se_a1
# (their BACI_results.tex, ppml_fe_bias ... exact), and its uncorrected SE against ses1.
#   cd /srv/dfeols && Rscript repo/replication/wz2021/table4_var.R tmp/wz2021/baci_example.csv \
#       build/wz2021/table4_var.csv [isic_id ...]
suppressMessages({library(data.table); library(fixest)})
a <- commandArgs(TRUE)
src <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(src, "wz_var.R"))
setFixest_nthreads(4)
# W&Z Table 4 (BACI_results.tex.tex): isiccode, ses1, se_a1
pub <- fread(text = "isiccode,ses1,se_a1
1,0.046,0.051
2,0.125,0.156
5,0.141,0.164
10,0.131,0.163
13,0.100,0.124
14,0.097,0.108
15,0.043,0.048
16,0.140,0.163
17,0.045,0.055
18,0.092,0.120
19,0.067,0.079
20,0.109,0.127
21,0.062,0.071
22,0.065,0.076
23,0.076,0.090
24,0.035,0.040
25,0.030,0.035
26,0.049,0.058
27,0.102,0.115
28,0.036,0.041
29,0.036,0.041
30,0.062,0.074
31,0.045,0.052
32,0.067,0.081
33,0.039,0.044
34,0.064,0.077
35,0.124,0.137
36,0.073,0.082
74,0.204,0.267
92,0.269,0.321
99,0.091,0.111
100,0.027,0.030")
d <- fread(a[1])
codes <- if (length(a) > 2) as.integer(a[-(1:2)]) else pub$isiccode
out <- rbindlist(lapply(codes, function(code) {
  s <- d[isiccode == code]
  t0 <- Sys.time()
  m <- fepois(trade ~ FTA | expyear + impyear + pair, data = s, cluster = ~pair,
              fixef.tol = 1e-10, glm.tol = 1e-10, glm.iter = 200, notes = FALSE)
  e <- s[obs(m)]  # (summary() re-reads s for the cluster variable: keep it whole)
  lam <- fitted(m)
  xt <- demean(e$FTA, e[, .(expyear, impyear, pair)], weights = lam, tol = 1e-10)[, 1]
  tt <- match(e$year, sort(unique(e$year)))
  v <- wz_var(e$trade, lam, xt, e$pair, e$exp_id, e$imp_id, tt)
  r <- data.table(isiccode = code, b = unname(coef(m)["FTA"]), se_fixest = unname(se(summary(m, ssc = ssc(fixef.K = "none")))["FTA"]),
                  se_orig = v$se_orig, se_corr = v$se, pairs = v$pairs, sec = as.numeric(Sys.time() - t0, units = "secs"))
  print(r)
  r
}))
out <- merge(out, pub, by = "isiccode", all.x = TRUE)
out[, `:=`(d_orig = round(se_orig, 3) - ses1, d_corr = round(se_corr, 3) - se_a1)]
fwrite(out, a[2])
print(out[, .(isiccode, se_orig = round(se_orig, 4), ses1, se_corr = round(se_corr, 4), se_a1, d_orig, d_corr)])
cat(sprintf("match at 3 dp: uncorrected %d/%d, corrected %d/%d\n", sum(abs(out$d_orig) < 5e-4), nrow(out),
            sum(abs(out$d_corr) < 5e-4), nrow(out)))
