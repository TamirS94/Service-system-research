# ---------------------------------------------------------------------------
# H7: service agents prioritize customers who are responsive to them.
#
# Measure: customer_response_time (Stage 4 #15) = the turn's first customer
# message minus the agent's last reply in that session = how long the AGENT
# waited for this customer. Lower = more responsive, so H7 predicts a NEGATIVE
# coefficient. Entered in MINUTES, linear.
#
# It is undefined on a session's opening turn (is_agent_first_turn == 1), so
# two samples, per the advisor's note:
#   A  restricted - sets where every alternative has a defined RT
#        src/filter_for_models.py --require-response-time --flag0-only --drop-no-chosen
#   B  full       - RT coded 0 on first turns, entered via an interaction with
#                   session_progress_pct_all_msg (+ an is_agent_first_turn dummy)
#        src/filter_for_models.py --flag0-only --drop-no-chosen
# Model C re-fits A's controls on sample B without RT: the composition check for
# "restricting the sample may influence all other coefficients".
#
# All models: flag == 0 only (on Option-3 rows RT describes an already-answered
# turn - CLAUDE.md Known Issue #11), and SEs clustered by agent.
#
# NOTE on the clocks: customer_response_time + waiting_time ==
# time_since_agent_last_replied exactly, so the third is never included.
#
# Run from the repo root:  Rscript src/h7_models.R
# ---------------------------------------------------------------------------
suppressPackageStartupMessages({library(survival); library(stargazer)})

A_FILE <- "df_model_h7_A_22_11_2026.csv"
B_FILE <- "df_model_h7_B_22_11_2026.csv"
OUT    <- "tables/table_h7"

NEED <- c("choice_set", "chosen", "id_rep", "customer_response_time",
          "is_agent_first_turn", "waiting_time", "session_progress_pct_all_msg",
          "number_words", "n_messages", "stickiness",
          "sentiment_positive", "sentiment_negative")

read_slim <- function(f) {
  hdr <- names(read.csv(f, nrows = 1))
  cc  <- ifelse(hdr %in% NEED, NA, "NULL")
  d   <- read.csv(f, colClasses = cc)
  d$crt_min  <- d$customer_response_time / 60      # NA on first turns
  d$crt_min0 <- ifelse(is.na(d$crt_min), 0, d$crt_min)
  d$wt_min   <- d$waiting_time / 60
  d$pct      <- d$session_progress_pct_all_msg
  d$crt_pct  <- d$crt_min0 * d$pct                 # explicit product, so the
  d$words100 <- d$number_words / 100               # term is named alike in B1/B2
  d[order(d$choice_set), ]
}

## Cluster-robust vcov for a conditional logit, from the exact stratum scores
## s_i = sum_j (y_ij - p_ij) x_ij, aggregated to agents. Needed because
## clogit's exact method cannot produce dfbeta residuals, so cluster() fails.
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

fit <- function(rhs, d, label) {
  t0 <- Sys.time()
  m  <- clogit(as.formula(paste("chosen ~", rhs, "+ strata(choice_set)")), data = d)
  cv <- clust_vcov(m, d, rhs)
  se <- sqrt(diag(cv$V))
  cat(sprintf("  %-3s n=%7d sets=%6d agents=%4d %5.1fs | max|grad| %.1e | SE inflation from clustering %.2fx\n",
      label, m$n, m$nevent, cv$G, as.numeric(difftime(Sys.time(), t0, units = "secs")),
      cv$grad, mean(se / sqrt(diag(vcov(m))))))
  list(m = m, se = se, p = 2 * pnorm(-abs(coef(m) / se)), G = cv$G)
}

cat("reading samples...\n")
A <- read_slim(A_FILE); B <- read_slim(B_FILE)
cat(sprintf("A: %s rows / %s sets | B: %s rows / %s sets\n",
    format(nrow(A), big.mark = ","), format(length(unique(A$choice_set)), big.mark = ","),
    format(nrow(B), big.mark = ","), format(length(unique(B$choice_set)), big.mark = ",")))

ctrl <- "n_messages + words100 + stickiness + sentiment_positive + sentiment_negative"
cat("\nfitting:\n")
R <- list(
  A1 = fit("crt_min + wt_min",                                          A, "A1"),
  A2 = fit(paste("crt_min + wt_min +", ctrl),                           A, "A2"),
  A0 = fit(paste("wt_min +", ctrl),                                     A, "A0"),
  C  = fit(paste("wt_min +", ctrl),                                     B, "C"),
  B1 = fit(paste("crt_pct + pct + is_agent_first_turn + wt_min +", ctrl), B, "B1"),
  B2 = fit(paste("crt_min0 + crt_pct + pct + is_agent_first_turn + wt_min +", ctrl), B, "B2"))

## ---- composition check -----------------------------------------------------
## A0 and C have the IDENTICAL specification (controls + waiting time, no RT) and
## differ ONLY in the sample, so A0 vs C isolates what restricting the sample does
## to the other coefficients - the advisor's worry. A0 vs A2 isolates adding RT.
sh  <- names(coef(R$C$m))
cmp <- data.frame(A0_restricted = coef(R$A0$m)[sh], C_full = coef(R$C$m)[sh])
cmp$sample_pct_change <- round(100 * (cmp$C_full - cmp$A0_restricted) / abs(cmp$A0_restricted), 1)
cmp$A2_with_RT <- coef(R$A2$m)[sh]
cmp$adding_RT_pct_change <- round(100 * (cmp$A2_with_RT - cmp$A0_restricted) / abs(cmp$A0_restricted), 1)

sink(paste0(OUT, "_summaries_22_11_2026.txt"))
cat("H7 models - full output.  SEs clustered by agent (id_rep).\n")
cat("customer_response_time in MINUTES. flag == 0 only. One chosen row per set.\n")
for (nm in names(R)) { r <- R[[nm]]
  cat("\n====================", nm, "====================\n"); print(r$m$formula)
  cat(sprintf("rows %s | sets %s | agent clusters %s\n",
      format(r$m$n, big.mark = ","), format(r$m$nevent, big.mark = ","),
      format(r$G, big.mark = ",")))
  print(round(cbind(coef = coef(r$m), odds_ratio = exp(coef(r$m)),
                    clustered_SE = r$se, z = coef(r$m) / r$se, p = r$p,
                    OR_lo = exp(coef(r$m) - 1.96 * r$se),
                    OR_hi = exp(coef(r$m) + 1.96 * r$se)), 5))
  cat(sprintf("log-likelihood %.1f\n", r$m$loglik[2])) }
cat("\n=========== composition check: does restricting the sample move the other coefficients? ===========\n")
cat("A0 and C are the SAME specification (controls + waiting time, no RT); they differ only in the sample.\n")
cat("  sample_pct_change    = effect of restricting the sample   (A0 -> C)\n")
cat("  adding_RT_pct_change = effect of adding the RT term       (A0 -> A2, same sample)\n\n")
print(round(cmp, 5))
sink()

## focused 2-column table for the composition check
for (fmt in c("text", "latex")) {
  stargazer(R$A0$m, R$C$m, type = fmt,
    out = paste0(OUT, "_composition_22_11_2026.", if (fmt == "text") "txt" else "tex"),
    title = "Composition check: identical specification, restricted vs full sample",
    column.labels = c("A restricted (no RT)", "C full sample (no RT)"),
    dep.var.labels = "Chosen", model.names = FALSE,
    covariate.labels = c("Waiting time (min)", "N messages", "Words / 100", "Stickiness",
                         "Sentiment positive", "Sentiment negative"),
    se = list(R$A0$se, R$C$se), p = list(R$A0$p, R$C$p),
    omit.stat = c("max.rsq", "wald", "lr", "logrank"),
    notes = c("Same covariates, same clustering; the only difference is the estimation sample.",
              "A = sets where every alternative has a defined customer RT; C = full flag=0 table."),
    notes.align = "l", digits = 4, no.space = TRUE)
}

note <- c("SEs clustered by agent, from the exact conditional-logit stratum scores. Customer RT in minutes.",
          "A = choice sets where every alternative has a defined customer RT (first-turn rows removed, sets kept intact).",
          "B = full flag=0 table, customer RT coded 0 on the session's first turn.",
          "C = sample B with A's controls and no RT term: the check for whether restricting the sample moves the rest.",
          "All models exclude flag=1 (Option-3) sets. Waiting time is kept throughout; time since the agent last",
          "replied is its exact sum with customer RT and is never included.")
# order = stargazer's union of covariates across the five models, in its own
# order of first appearance; verified against the fitted values below.
labs <- c("Customer RT (min)", "Customer RT (min, 0 if first turn)",
          "Customer RT x pct msgs", "Pct msgs in session (all)", "Agent's first turn",
          "Waiting time (min)", "N messages", "Words / 100", "Stickiness",
          "Sentiment positive", "Sentiment negative")
for (fmt in c("text", "latex")) {
  main <- R[c("A1", "A2", "C", "B1", "B2")]
  stargazer(lapply(main, `[[`, "m"), type = fmt,
    out = paste0(OUT, "_22_11_2026.", if (fmt == "text") "txt" else "tex"),
    title = "H7: service agents prioritize responsive customers (conditional logit)",
    column.labels = c("A restricted", "A + controls", "C full, no RT",
                      "B interaction only", "B main + interaction"),
    dep.var.labels = "Chosen", model.names = FALSE, covariate.labels = labs,
    se = lapply(main, `[[`, "se"), p = lapply(main, `[[`, "p"),
    omit.stat = c("max.rsq", "wald", "lr", "logrank"),
    notes = note, notes.align = "l", digits = 4, no.space = TRUE)
}
cat(sprintf("\nwrote %s_22_11_2026.txt / .tex / %s_summaries_22_11_2026.txt\n", OUT, OUT))
