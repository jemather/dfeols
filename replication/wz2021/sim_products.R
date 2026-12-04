# SPDX-License-Identifier: GPL-3.0-or-later
# Weidner & Zylkin (2021) three-way FE-PPML simulation, extended with a product dimension.
#
# W&Z's DGP (their package: "Save draws ... .do", "Main simulations for DGP k .do"), per product k:
#   y_ijkt = exp(a_ikt + g_jkt + e_ijk + x_ijkt) * w_ijkt          (beta = 1)
#   a, g, e ~ N(0, sd 1/16)   (Mata rnormal's 4th argument is the SD)
#   x_ijk1 = a + g + v,  x_ijkt = x_ijk,t-1 / 2 + a + g + v,  v ~ N(0, sd 1/2)
#   w log-normal, mean 1, variance s2 by DGP (I: lambda^-2, II: lambda^-1, III: 1,
#   IV: .5 lambda^-1 + .5 exp(2x)), its normal z AR(1) within pair, rho .3.
# All N x N pairs, i = j included, as their code. Products are independent draws, so the pooled
# four-way model (i^k^t, j^k^t, i^j^k) is P three-way problems sharing beta: the question is
# whether bias / SE grows with P (docs/scale_structure.md, W&Z section).
#
# Per replication: pooled FE-PPML b with CRV1 SEs by pair-product and by pair, and the
# split-panel jackknife (W&Z eq. 14 / their sim code: 2 b - mean of the 4 fits on exporter half x
# importer half, halves i <= N/2 and j <= N/2).
#
# Rscript sim_products.R --dgp 2 --N 50 --T 5 --P 1,4,16 --reps 500 --seed 1 --out results.json

suppressPackageStartupMessages({
  library(data.table)
  library(fixest)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
opt <- list(dgp = "2", N = "50", T = "5", P = "1", reps = "100", seed = "1", out = "", threads = "4",
            jackknife = "1")
for (a in seq(1, length(args), by = 2)) opt[[sub("^--", "", args[a])]] <- args[a + 1]
dgps <- as.integer(strsplit(opt$dgp, ",")[[1]])
N <- as.integer(opt$N); TT <- as.integer(opt$T); Ps <- as.integer(strsplit(opt$P, ",")[[1]])
reps <- as.integer(opt$reps); jk <- opt$jackknife == "1"
setFixest_nthreads(as.integer(opt$threads))

draw <- function(N, TT, P) {
  # one draw of all products; rows ordered k, t, j, i
  d <- CJ(k = seq_len(P), t = seq_len(TT), j = seq_len(N), i = seq_len(N))
  a <- array(rnorm(N * TT * P, 0, 1 / 16), c(N, TT, P))  # a[i, t, k]
  g <- array(rnorm(N * TT * P, 0, 1 / 16), c(N, TT, P))  # g[j, t, k]
  e <- array(rnorm(N * N * P, 0, 1 / 16), c(N, N, P))    # e[i, j, k]
  ai <- a[cbind(d$i, d$t, d$k)]
  gj <- g[cbind(d$j, d$t, d$k)]
  eij <- e[cbind(d$i, d$j, d$k)]
  # x and z by pair-product over t: arrays [i, j, k, t]
  x <- array(0, c(N, N, P, TT)); z <- array(0, c(N, N, P, TT))
  A <- aperm(array(a, c(N, TT, P, N)), c(1, 4, 3, 2))  # a[i,t,k] -> [i, j, k, t]
  G <- aperm(array(g, c(N, TT, P, N)), c(4, 1, 3, 2))  # g[j,t,k] -> [i, j, k, t]
  rho <- 0.3
  for (tt in seq_len(TT)) {
    v <- rnorm(N * N * P, 0, 1 / 2)
    zz <- rnorm(N * N * P)
    if (tt == 1) {
      x[, , , 1] <- A[, , , 1] + G[, , , 1] + v
      z[, , , 1] <- zz
    } else {
      x[, , , tt] <- x[, , , tt - 1] / 2 + A[, , , tt] + G[, , , tt] + v
      z[, , , tt] <- rho * z[, , , tt - 1] + sqrt(1 - rho^2) * zz
    }
  }
  idx <- cbind(d$i, d$j, d$k, d$t)
  d[, x := x[idx]]
  d[, z := z[idx]]
  d[, lambda := exp(ai + gj + eij + x)]
  d
}

omega <- function(d, dgp) {
  s2 <- switch(dgp,
    d$lambda^-2,
    d$lambda^-1,
    rep(1, nrow(d)),
    0.5 * d$lambda^-1 + 0.5 * exp(2 * d$x)
  )
  exp(log(1 / sqrt(1 + s2)) + sqrt(log(1 + s2)) * d$z)
}

fit1 <- function(d, cl = TRUE) {
  f <- tryCatch(
    fepois(y ~ x | i^k^t + j^k^t + i^j^k, data = d, vcov = if (cl) ~ i^j^k else "iid",
           notes = FALSE, warn = FALSE),
    error = function(err) NULL
  )
  f
}

rows <- list()
set.seed(as.integer(opt$seed))
t0 <- Sys.time()
for (r in seq_len(reps)) {
  for (P in Ps) {
    d0 <- draw(N, TT, P)
    for (dgp in dgps) {
      d <- copy(d0)
      d[, y := lambda * omega(d0, dgp)]
      f <- fit1(d)
      if (is.null(f)) next
      b <- unname(coef(f)["x"])
      se_pp <- unname(se(f)["x"])
      se_p <- unname(se(summary(f, vcov = ~ i^j))["x"])
      bj <- NA_real_
      if (jk) {
        h <- N / 2
        sub <- c()
        for (si in c(TRUE, FALSE)) for (sj in c(TRUE, FALSE)) {
          ds <- d[((i <= h) == si) & ((j <= h) == sj)]
          fs <- fit1(ds, cl = FALSE)
          sub <- c(sub, if (is.null(fs)) NA_real_ else unname(coef(fs)["x"]))
        }
        bj <- 2 * b - mean(sub)
      }
      rows[[length(rows) + 1]] <- list(rep = r, dgp = dgp, N = N, T = TT, P = P, n = nobs(f),
                                       b = b, se_pairprod = se_pp, se_pair = se_p, b_jack = bj,
                                       iter = f$iterations)
    }
  }
  if (r %% 10 == 0) message(sprintf("rep %d / %d, %.0f s", r, reps, as.numeric(Sys.time() - t0, units = "secs")))
}
res <- rbindlist(rows)

summ <- res[, {
  sd_b <- sd(b)
  list(reps = .N, bias100 = 100 * mean(b - 1), bias_se = mean(b - 1) / mean(se_pairprod),
       se_sd = mean(se_pairprod) / sd_b, se_pair_sd = mean(se_pair) / sd_b,
       cover = mean(abs(b - 1) <= 1.96 * se_pairprod),
       cover_pair = mean(abs(b - 1) <= 1.96 * se_pair),
       jack_bias100 = 100 * mean(b_jack - 1, na.rm = TRUE),
       jack_se_sd = mean(se_pairprod) / sd(b_jack, na.rm = TRUE),
       jack_cover = mean(abs(b_jack - 1) <= 1.96 * se_pairprod, na.rm = TRUE))
}, by = .(dgp, N, T, P)]
print(summ, digits = 3)
if (nzchar(opt$out)) {
  write_json(list(opt = opt, summary = summ, reps = res,
                  fixest = as.character(packageVersion("fixest")),
                  seconds = as.numeric(Sys.time() - t0, units = "secs")),
             opt$out, digits = NA, auto_unbox = TRUE, pretty = FALSE)
}
