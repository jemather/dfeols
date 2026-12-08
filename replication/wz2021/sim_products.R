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
# importer half, halves i <= N/2 and j <= N/2), and their analytical correction (wz_analytic).
# With --analytic 1 also W&Z's bias-corrected variance (eq. 13, wz_var.R, exporter i^k, importer
# j^k, cluster pair-product): se_corr, reported with b, the jackknife and the analytical b.
# Variant B (--xcommon 1 --zshare s): x_ijt the same for every product, driven by country-year
# parts shared by the products' FEs; share s of the error's variance a pair part common to all
# products.
#
# Rscript sim_products.R --dgp 2 --N 50 --T 5 --P 1,4,16 --reps 500 --seed 1 --out results.json

suppressPackageStartupMessages({
  library(data.table)
  library(fixest)
  library(jsonlite)
})
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "wz_var.R"))

args <- commandArgs(trailingOnly = TRUE)
opt <- list(dgp = "2", N = "50", T = "5", P = "1", reps = "100", seed = "1", out = "", threads = "4",
            jackknife = "1", analytic = "1", xcommon = "0", zshare = "0")
for (a in seq(1, length(args), by = 2)) opt[[sub("^--", "", args[a])]] <- args[a + 1]
dgps <- as.integer(strsplit(opt$dgp, ",")[[1]])
N <- as.integer(opt$N); TT <- as.integer(opt$T); Ps <- as.integer(strsplit(opt$P, ",")[[1]])
reps <- as.integer(opt$reps); jk <- opt$jackknife == "1"; an <- opt$analytic == "1"
xcommon <- opt$xcommon == "1"; zshare <- as.numeric(opt$zshare)
setFixest_nthreads(as.integer(opt$threads))

draw <- function(N, TT, P, xcommon = FALSE, zshare = 0) {
  # one draw of all products; rows ordered k, t, j, i
  d <- CJ(k = seq_len(P), t = seq_len(TT), j = seq_len(N), i = seq_len(N))
  a <- array(rnorm(N * TT * P, 0, 1 / 16), c(N, TT, P))  # a[i, t, k]
  g <- array(rnorm(N * TT * P, 0, 1 / 16), c(N, TT, P))  # g[j, t, k]
  if (xcommon) {
    # variant B: a country-year part c_it (d_jt) shared by every product's FE drives one x_ijt
    # common to all products, as a pair-year policy (an RTA) would
    cc <- rnorm(N * TT, 0, 1 / 16); dd <- rnorm(N * TT, 0, 1 / 16)
    a <- a + array(cc, c(N, TT, P)); g <- g + array(dd, c(N, TT, P))
  }
  e <- array(rnorm(N * N * P, 0, 1 / 16), c(N, N, P))    # e[i, j, k]
  ai <- a[cbind(d$i, d$t, d$k)]
  gj <- g[cbind(d$j, d$t, d$k)]
  eij <- e[cbind(d$i, d$j, d$k)]
  # x and z by pair-product over t: arrays [i, j, k, t]
  x <- array(0, c(N, N, P, TT)); z <- array(0, c(N, N, P, TT))
  A <- aperm(array(a, c(N, TT, P, N)), c(1, 4, 3, 2))  # a[i,t,k] -> [i, j, k, t]
  G <- aperm(array(g, c(N, TT, P, N)), c(4, 1, 3, 2))  # g[j,t,k] -> [i, j, k, t]
  rho <- 0.3
  if (xcommon) {  # x's drivers: the shared parts only, the same for every k
    C <- aperm(array(cc, c(N, TT, P, N)), c(1, 4, 3, 2))
    D <- aperm(array(dd, c(N, TT, P, N)), c(4, 1, 3, 2))
  } else {
    C <- A; D <- G
  }
  for (tt in seq_len(TT)) {
    v <- if (xcommon) rep(rnorm(N * N, 0, 1 / 2), P) else rnorm(N * N * P, 0, 1 / 2)
    # error: a pair part shared by all products (share zshare of the variance) + a product part
    zz <- sqrt(zshare) * rep(rnorm(N * N), P) + sqrt(1 - zshare) * rnorm(N * N * P)
    if (tt == 1) {
      x[, , , 1] <- C[, , , 1] + D[, , , 1] + v
      z[, , , 1] <- zz
    } else {
      x[, , , tt] <- x[, , , tt - 1] / 2 + C[, , , tt] + D[, , , tt] + v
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

pinv <- function(M, tol = 1e-10) {
  sv <- svd(M)
  keep <- sv$d > tol * max(sv$d)
  sv$v[, keep, drop = FALSE] %*% (t(sv$u[, keep, drop = FALSE]) / sv$d[keep])
}

wz_analytic <- function(d, f, N) {
  # W&Z (2021) analytical bias of the three-way FE-PPML coefficient, as their Stata
  # ppml_fe_bias (point estimate only; `analyticalbiascorrection` in ppml_fe_bias.ado),
  # with exporter = i^k and importer = j^k so the product-specific four-way model is three-way.
  # Balanced panels (every pair has all T years), one regressor.
  lam <- fitted(f)
  xt <- demean(d$x, d[, .(ikt = paste(i, k, t), jkt = paste(j, k, t), ijk = paste(i, j, k))],
               weights = lam, tol = 1e-10)[, 1]
  o <- order(d$k, d$i, d$j, d$t)
  TT <- max(d$t); np <- nrow(d) / TT
  L <- matrix(lam[o], np, TT, byrow = TRUE)
  E <- matrix(d$y[o], np, TT, byrow = TRUE) - L
  X <- matrix(xt[o], np, TT, byrow = TRUE)
  ex <- (d$k[o][seq(1, nrow(d), TT)] - 1) * N + d$i[o][seq(1, nrow(d), TT)]
  im <- (d$k[o][seq(1, nrow(d), TT)] - 1) * N + d$j[o][seq(1, nrow(d), TT)]
  S <- rowSums(L); th <- L / S
  cix <- function(s, t) (s - 1) * TT + t  # T x T blocks as rows of T^2, row-major
  H <- xHS <- xG <- SS <- matrix(0, np, TT * TT)
  for (s in seq_len(TT)) for (t in seq_len(TT)) H[, cix(s, t)] <- S * ((s == t) * th[, s] - th[, s] * th[, t])
  Hx <- matrix(0, np, TT)
  for (t in seq_len(TT)) for (s in seq_len(TT)) Hx[, t] <- Hx[, t] + H[, cix(t, s)] * X[, s]
  for (s in seq_len(TT)) for (t in seq_len(TT)) {
    xHS[, cix(s, t)] <- E[, s] * Hx[, t]
    xG[, cix(s, t)] <- -(H[, cix(s, t)] * X[, s] + H[, cix(t, s)] * X[, t])
    SS[, cix(s, t)] <- E[, s] * E[, t]
  }
  side <- function(g) {
    Hg <- rowsum(H, g); xHSg <- rowsum(xHS, g); xGg <- rowsum(xG, g); SSg <- rowsum(SS, g)
    b1 <- b2 <- numeric(nrow(Hg))
    for (r in seq_len(nrow(Hg))) {
      Hi <- pinv(matrix(Hg[r, ], TT, TT, byrow = TRUE))
      b1[r] <- sum(diag(matrix(xHSg[r, ], TT, TT, byrow = TRUE) %*% Hi))
      b2[r] <- sum(diag(Hi %*% matrix(xGg[r, ], TT, TT, byrow = TRUE) %*% Hi %*%
                          matrix(SSg[r, ], TT, TT, byrow = TRUE)))
    }
    list(val = -mean(b1) + mean(b2) / 2, n = nrow(Hg))
  }
  B <- side(ex); D <- side(im)
  W <- sum(L * X^2) / np
  # their small-sample factors N/(N-1), with N the countries per product (the partners of each
  # exporter-product), and B / (pairs per exporter), D / (pairs per importer)
  (N / (N - 1) * B$val / (np / B$n) + N / (N - 1) * D$val / (np / D$n)) / W
}

rows <- list()
set.seed(as.integer(opt$seed))
t0 <- Sys.time()
for (r in seq_len(reps)) {
  for (P in Ps) {
    d0 <- draw(N, TT, P, xcommon, zshare)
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
      ba <- if (an) b - wz_analytic(d, f, N) else NA_real_
      sc <- NA_real_
      if (an) {
        xt <- demean(d$x, d[, .(ikt = paste(i, k, t), jkt = paste(j, k, t), ijk = paste(i, j, k))],
                     weights = fitted(f), tol = 1e-10)[, 1]
        sc <- wz_var(d$y, fitted(f), xt, ((d$k - 1) * N + d$i) * N + d$j, (d$k - 1) * N + d$i,
                     (d$k - 1) * N + d$j, d$t, group = d$k, ginv = ginv_chol)$se
      }
      rows[[length(rows) + 1]] <- list(rep = r, dgp = dgp, N = N, T = TT, P = P, n = nobs(f),
                                       xcommon = xcommon, zshare = zshare,
                                       b = b, se_pairprod = se_pp, se_pair = se_p, b_jack = bj,
                                       b_analytic = ba, se_corr = sc,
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
       jack_cover = mean(abs(b_jack - 1) <= 1.96 * se_pairprod, na.rm = TRUE),
       jack_cover_pair = mean(abs(b_jack - 1) <= 1.96 * se_pair, na.rm = TRUE),
       an_bias100 = 100 * mean(b_analytic - 1, na.rm = TRUE),
       an_se_sd = mean(se_pairprod) / sd(b_analytic, na.rm = TRUE),
       an_cover = mean(abs(b_analytic - 1) <= 1.96 * se_pairprod, na.rm = TRUE),
       an_cover_pair = mean(abs(b_analytic - 1) <= 1.96 * se_pair, na.rm = TRUE),
       cse_sd = mean(se_corr) / sd_b,
       cover_cse = mean(abs(b - 1) <= 1.96 * se_corr),
       jack_cover_cse = mean(abs(b_jack - 1) <= 1.96 * se_corr, na.rm = TRUE),
       an_cse_sd = mean(se_corr) / sd(b_analytic, na.rm = TRUE),
       an_cover_cse = mean(abs(b_analytic - 1) <= 1.96 * se_corr, na.rm = TRUE))
}, by = .(dgp, N, T, P, xcommon, zshare)]
print(summ, digits = 3)
if (nzchar(opt$out)) {
  write_json(list(opt = opt, summary = summ, reps = res,
                  fixest = as.character(packageVersion("fixest")),
                  seconds = as.numeric(Sys.time() - t0, units = "secs")),
             opt$out, digits = NA, auto_unbox = TRUE, pretty = FALSE)
}
