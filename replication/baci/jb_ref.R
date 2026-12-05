# SPDX-License-Identifier: GPL-3.0-or-later
# D13 B2: fixest reference fits of Jean & Bureau with all three FEs, on jb.py's sample CSV.
#
#   Rscript jb_ref.R <sample.csv> <out.json>
#
# J1 fepois v ~ lm, J1lt fepois v ~ lt, J2 fepois v ~ lm_first + lm_later, J3 feols pos ~ lm;
# FEs i^chain^t + j^chain^t + i^j^chain. SEs: CRV1 by pair (dfeols's) and by triplet ijc
# (J&B's). fixest defaults otherwise (glm.tol 1e-8, fixef.tol 1e-6).
suppressPackageStartupMessages({ library(fixest); library(data.table); library(jsonlite) })
a <- commandArgs(trailingOnly = TRUE)
d <- fread(a[1], select = c("t", "i", "j", "chain", "pair", "ijc", "v", "pos", "lt", "lm", "lm_first", "lm_later"))
setFixest_notes(FALSE)
fe <- "i^chain^t + j^chain^t + i^j^chain"
runs <- list(J1 = c("v ~ lm", "pois"), J1lt = c("v ~ lt", "pois"), J2 = c("v ~ lm_first + lm_later", "pois"),
             J3 = c("pos ~ lm", "ols"))
only <- if (length(a) > 2) strsplit(a[3], ",")[[1]] else names(runs)
res <- list(rows = nrow(d), fixest = as.character(packageVersion("fixest")), nthreads = getFixest_nthreads())
for (k in only) {
  t0 <- proc.time()[["elapsed"]]
  f <- as.formula(paste(runs[[k]][1], "|", fe))
  m <- if (runs[[k]][2] == "pois") fepois(f, d, cluster = ~pair) else feols(f, d, cluster = ~pair)
  res[[k]] <- list(N = nobs(m), b = as.list(coef(m)), se_pair = as.list(se(m, cluster = ~pair)),
                   se_ijc = as.list(se(m, cluster = ~ijc)),
                   iterations = if (!is.null(m$iterations)) m$iterations else NA,
                   fe_sizes = as.list(m$fixef_sizes), sec = round(proc.time()[["elapsed"]] - t0, 1))
  rm(m); gc()
  cat(k, "done", res[[k]]$sec, "s\n")
  writeLines(toJSON(res, auto_unbox = TRUE, digits = NA, pretty = TRUE), a[2])
}
s <- readLines("/proc/self/status")
res$vmhwm_gb <- round(as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", s, value = TRUE))) / 2^20, 2)
writeLines(toJSON(res, auto_unbox = TRUE, digits = NA, pretty = TRUE), a[2])
