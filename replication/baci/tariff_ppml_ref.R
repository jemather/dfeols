# SPDX-License-Identifier: GPL-3.0-or-later
# D13: fixest reference fits of the tariff PPML on one Parquet file (baci_tariff_v2's R0 tier).
#
#   Rscript tariff_ppml_ref.R <data.parquet> <out.json>
#
# Sample (Ted 2026-12-02): lt not null, t <= 2023, spec_drop == FALSE.
# P1: fepois(v ~ lt | i^chain^t + j^chain^t + i^j^chain)
# P2: fepois(v ~ lt + rta | same FEs)   (rows with rta null drop out)
# CRV1 by pair (i * 1000 + j), and hetero. fixest's defaults otherwise (glm.tol 1e-8, fixef.tol
# 1e-6; separated observations and FE-only groups dropped). Writes N, b, se, iterations, seconds
# and VmHWM to <out.json>.
suppressPackageStartupMessages({ library(fixest); library(jsonlite) })
a <- commandArgs(trailingOnly = TRUE)
cols <- c("t", "i", "j", "chain", "pair", "v", "lt", "rta", "spec_drop")
# nanoparquet where installed (OSCER), else arrow (valiant), as byz_ref.R
d <- if (requireNamespace("nanoparquet", quietly = TRUE)) {
  nanoparquet::read_parquet(a[1], col_select = cols)
} else {
  as.data.frame(arrow::read_parquet(a[1], col_select = dplyr::all_of(cols)))
}
d <- d[!is.na(d$lt) & d$t <= 2023 & !d$spec_drop, ]
setFixest_notes(FALSE)
fe <- "i^chain^t + j^chain^t + i^j^chain"
res <- list(rows = nrow(d), fixest = as.character(packageVersion("fixest")), R = R.version.string,
            nthreads = getFixest_nthreads())
one <- function(m, t0) {
  b <- coef(m)
  list(N = nobs(m), b = as.list(b),
       se_pair = as.list(se(m, cluster = ~pair)), se_hetero = as.list(se(m, vcov = "hetero")),
       iterations = if (!is.null(m$iterations)) m$iterations else NA,
       fe_sizes = as.list(m$fixef_sizes), sec = round(proc.time()[["elapsed"]] - t0, 1))
}
for (k in c("P1", "P2")) {
  rhs <- if (k == "P1") "lt" else "lt + rta"
  t0 <- proc.time()[["elapsed"]]
  m <- fepois(as.formula(paste("v ~", rhs, "|", fe)), d, cluster = ~pair)
  res[[k]] <- one(m, t0); rm(m); gc()
  cat(k, "done\n")
}
s <- readLines("/proc/self/status"); res$vmhwm_gb <- round(as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", s, value = TRUE))) / 2^20, 2)
writeLines(toJSON(res, auto_unbox = TRUE, digits = NA, pretty = TRUE), a[2])
