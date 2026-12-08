# SPDX-License-Identifier: GPL-3.0-or-later
# Weidner & Zylkin (2021) bias-corrected variance of the three-way FE-PPML coefficient (their
# eq. 13; the `exact` branch of `analyticalbiascorrection` in ppml_fe_bias.ado, read, not run),
# one regressor. Pair-clustered scores are corrected for the leverage of the estimated FEs and x:
#   SSh_ij = (I_T - H_ij (x_ij V_x x_ij' + d_ij V_FE d_ij'))^-1 S_ij S_ij'
#   V = (sum_ij x_ij' SSh_ij x_ij) / W^2 * NN / (NN - 1),  W = sum lambda x~^2
# H_ij = S_ij (diag theta - theta theta'), theta = lambda_ij / S_ij; x_ij the FE-demeaned x;
# d_ij the raw exporter-t and importer-t dummies of the pair; V_FE a generalized inverse of the
# it/jt Hessian with the pair FE profiled out, sum_ij d~' Lambda d~ (= H_ij blocks). Stata's
# invsym zeroes the columns that depend on earlier ones; R's LINPACK QR keeps the same columns.
# `group` (e.g. product k) splits V_FE into independent blocks when every FE nests in it.
# ginv: ginv_order (Stata's choice of columns; matches W&Z Table 4) or ginv_chol (faster).

ginv_order <- function(M, tol = 1e-9) {
  # generalized inverse keeping the first maximal set of independent columns, in order
  q <- qr(M, tol = tol, LAPACK = FALSE)
  keep <- sort(q$pivot[seq_len(q$rank)])
  V <- matrix(0, nrow(M), ncol(M))
  V[keep, keep] <- solve(M[keep, keep])
  V
}

ginv_chol <- function(M) {
  # faster generalized inverse (pivoted Cholesky, LAPACK dpstrf); the result of wz_var does not
  # depend on the generalized inverse when every pair has all T years (as in the simulation)
  R <- suppressWarnings(chol(M, pivot = TRUE))
  r <- attr(R, "rank"); keep <- attr(R, "pivot")[seq_len(r)]
  V <- matrix(0, nrow(M), ncol(M))
  V[keep, keep] <- chol2inv(R[seq_len(r), seq_len(r), drop = FALSE])
  V
}

wz_var <- function(y, lam, xt, pair, ex, im, t, group = NULL, ginv = ginv_order) {
  # y, lam (fitted), xt (demeaned x), ids per row; t in 1..T; balanced after filling zeros
  TT <- max(t)
  pid <- match(pair, sort(unique(pair))); np <- max(pid)
  L <- Y <- X <- matrix(0, np, TT)
  L[cbind(pid, t)] <- lam; Y[cbind(pid, t)] <- y; X[cbind(pid, t)] <- xt
  first <- !duplicated(pid)
  pex <- integer(np); pim <- integer(np); pg <- integer(np)
  pex[pid[first]] <- ex[first]; pim[pid[first]] <- im[first]
  pg[pid[first]] <- if (is.null(group)) 1L else match(group, sort(unique(group)))[first]
  E <- Y - L
  S <- rowSums(L); th <- L / S
  W <- sum(L * X^2)
  ci <- function(s, u) (s - 1) * TT + u  # T x T block as a row of T^2, row-major
  H <- matrix(0, np, TT * TT)
  for (s in seq_len(TT)) for (u in seq_len(TT)) H[, ci(s, u)] <- S * ((s == u) * th[, s] - th[, s] * th[, u])
  # d_ij V_FE d_ij', block by group
  dVd <- matrix(0, np, TT * TT)
  for (g in unique(pg)) {
    r <- which(pg == g)
    ue <- sort(unique(pex[r])); um <- sort(unique(pim[r]))
    ie <- match(pex[r], ue); im_ <- match(pim[r], um)
    ne <- length(ue); F <- (ne + length(um)) * TT
    M <- matrix(0, F, F)
    ce <- function(a, s) (a - 1) * TT + s
    cm <- function(b, s) ne * TT + (b - 1) * TT + s
    for (s in seq_len(TT)) for (u in seq_len(TT)) {
      h <- H[r, ci(s, u)]
      # exporter-exporter, importer-importer: sums over partners; cross blocks: the pair's H
      ae <- seq_along(ue)
      M[cbind(ce(ae, s), ce(ae, u))] <- M[cbind(ce(ae, s), ce(ae, u))] + rowsum(h, ie)[, 1]
      M[cbind(cm(seq_along(um), s), cm(seq_along(um), u))] <-
        M[cbind(cm(seq_along(um), s), cm(seq_along(um), u))] + rowsum(h, im_)[, 1]
      M[cbind(ce(ie, s), cm(im_, u))] <- M[cbind(ce(ie, s), cm(im_, u))] + h
      M[cbind(cm(im_, s), ce(ie, u))] <- M[cbind(cm(im_, s), ce(ie, u))] + h
    }
    V <- ginv(M)
    for (s in seq_len(TT)) for (u in seq_len(TT)) {
      dVd[r, ci(s, u)] <- V[cbind(ce(ie, s), ce(ie, u))] + V[cbind(ce(ie, s), cm(im_, u))] +
        V[cbind(cm(im_, s), ce(ie, u))] + V[cbind(cm(im_, s), cm(im_, u))]
    }
  }
  # per pair: w = (I - H (x x' / W + dVd))^-1 e, batched over pairs (Gauss-Jordan on the T x T
  # blocks; the blocks are I minus a leverage, no pivoting needed unless a leverage reaches 1)
  A <- matrix(0, np, TT * TT)
  for (s in seq_len(TT)) for (u in seq_len(TT)) {
    acc <- numeric(np)
    for (r in seq_len(TT)) acc <- acc + H[, ci(s, r)] * (X[, r] * X[, u] / W + dVd[, ci(r, u)])
    A[, ci(s, u)] <- (s == u) - acc
  }
  w <- E
  for (k in seq_len(TT)) {
    piv <- A[, ci(k, k)]
    for (u in seq_len(TT)) A[, ci(k, u)] <- A[, ci(k, u)] / piv
    w[, k] <- w[, k] / piv
    for (r in seq_len(TT)[-k]) {
      f <- A[, ci(r, k)]
      for (u in seq_len(TT)) A[, ci(r, u)] <- A[, ci(r, u)] - f * A[, ci(k, u)]
      w[, r] <- w[, r] - f * w[, k]
    }
  }
  ex_ <- rowSums(E * X)
  om <- sum(rowSums(X * w) * ex_)
  om0 <- sum(ex_^2)
  k <- np / (np - 1)
  list(se = sqrt(om / W^2 * k), se_orig = sqrt(om0 / W^2 * k), pairs = np)
}
