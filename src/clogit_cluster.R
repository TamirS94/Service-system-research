# ---------------------------------------------------------------------------
# Cluster-robust SEs for a conditional logit, clustered by agent.
#
# clogit()'s exact method cannot produce dfbeta residuals, so passing
# cluster = id_rep errors out ("dfbeta residuals are not available for the
# exact method"). This builds the sandwich directly from the exact
# conditional-logit score,
#       s_i = sum_j (y_ij - p_ij) x_ij     (one choice set i)
# which is valid because every set here has exactly one chosen row. Stratum
# scores are then summed within agent. Validated by max|sum of scores| ~ 0 at
# the MLE (printed by fit_cl()).
#
# Sourced by src/h7_models.R and src/h7_models_simple.R.
# ---------------------------------------------------------------------------
suppressPackageStartupMessages({library(survival)})

clust_vcov <- function(m, d, rhs) {
  X <- model.matrix(as.formula(paste("~", rhs)), data = d)[, -1, drop = FALSE]
  nrm  <- function(v) sapply(strsplit(v, ":"), function(z) paste(sort(z), collapse = ":"))
  cn   <- nrm(colnames(X)); want <- nrm(names(coef(m)))
  stopifnot(setequal(cn, want))
  X  <- X[, match(want, cn), drop = FALSE]
  xb <- as.vector(X %*% coef(m))
  g  <- d$choice_set
  grp <- function(v, f) as.vector(tapply(v, g, f)[as.character(g)])  # as.vector:
  e  <- exp(xb - grp(xb, max))                                  # tapply gives a 1-d
  p  <- e / grp(e, sum)                                         # array, not a vector
  U  <- (d$chosen - p) * X
  Si <- rowsum(U, g)                                            # per choice set
  ag <- tapply(d$id_rep, g, function(z) z[1])
  Sg <- rowsum(Si, ag[rownames(Si)])                            # per agent
  G  <- nrow(Sg); V <- vcov(m)
  list(V = V %*% crossprod(Sg) %*% V * (G / (G - 1)), G = G,
       grad = max(abs(colSums(U))),                             # must be ~0 at the MLE
       V_iid = V %*% crossprod(Si) %*% V)
}

fit_cl <- function(rhs, d, label) {
  t0 <- Sys.time()
  m  <- clogit(as.formula(paste("chosen ~", rhs, "+ strata(choice_set)")), data = d)
  cv <- clust_vcov(m, d, rhs)
  se <- sqrt(diag(cv$V))
  cat(sprintf("  %-4s n=%8s sets=%8s agents=%4d %5.1fs | max|grad| %.1e | SE inflation %.2fx\n",
      label, format(m$n, big.mark = ","), format(m$nevent, big.mark = ","), cv$G,
      as.numeric(difftime(Sys.time(), t0, units = "secs")), cv$grad,
      mean(se / sqrt(diag(vcov(m))))))
  list(m = m, se = se, p = 2 * pnorm(-abs(coef(m) / se)), G = cv$G)
}

coef_table <- function(r) round(cbind(
  coef = coef(r$m), odds_ratio = exp(coef(r$m)), clustered_SE = r$se,
  z = coef(r$m) / r$se, p = r$p,
  OR_lo = exp(coef(r$m) - 1.96 * r$se), OR_hi = exp(coef(r$m) + 1.96 * r$se)), 5)
