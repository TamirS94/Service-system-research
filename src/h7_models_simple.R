# ---------------------------------------------------------------------------
# H7: service agents prioritize customers who are responsive to them.
#
#   chosen ~ customer RT (minutes) + controls [ + waiting time ] + strata(choice_set)
#
# Samples (flag == 0, one chosen row per set, built by src/filter_for_models.py):
#   A  df_model_h7_A_22_11_2026.csv    799,061 rows - every alternative has a
#                                      defined customer RT
#   B  df_model_h7_B_22_11_2026.csv  1,189,165 rows - full table, customer RT
#                                      coded 0 on a session's first turn
#
# SEs clustered by agent via src/clogit_cluster.R.
# Run from the REPO ROOT:  Rscript src/h7_models_simple.R        (~30 seconds)
# ---------------------------------------------------------------------------
suppressPackageStartupMessages({library(survival); library(stargazer)})
source("src/clogit_cluster.R")


# ===========================================================================
# ===============  EDIT HERE: the model's variables  ========================
# ===========================================================================
# Everything about which variables are in which model lives in this block.
#
# CONTROLS = the covariates every model shares.
#   To ADD one:    put its column name in CONTROLS (+ a LABELS entry if you want
#                  a nicer name than the raw column). Nothing else to change.
#   To REMOVE one: delete it from CONTROLS.
#
# MODELS = the table's columns: which customer-RT variant each one uses and
#   whether waiting time is in it. Add, remove or reorder these freely; the
#   table's column headers come from the `label` fields.
#
# Derived variables available to any formula (built in read_slim below):
#   crt_min   customer_response_time / 60   (NA on a session's first turn)
#   crt_min0  crt_min with the NAs set to 0
#   wt_min    waiting_time / 60
# Everything else must be a real column of the Stage 4 table. See CLAUDE.md for
# the full column list and for which columns can be main effects - anything
# constant within a choice set (workload, set_size, hour, flag,
# active_concurrency_*) is dropped by clogit and comes out as NA.

CONTROLS <- c("first_msg_sentiment",        # first customer message, capped +-3
              "first_msg_number_words")     # first customer message, capped at 200

MODELS <- list(
  # name        sample  terms before the controls          column header
  list(name = "A1",  sample = "A", terms = "crt_min",            label = "A"),
  list(name = "A2",  sample = "A", terms = "crt_min + wt_min",   label = "A + waiting time"),
  list(name = "B1",  sample = "B", terms = "crt_min0",           label = "B"),
  list(name = "B2",  sample = "B", terms = "crt_min0 + wt_min",  label = "B + waiting time")
)

# Extra models written to the summaries file but kept OUT of the main table.
MODELS_EXTRA <- list(
  list(name = "B1d", sample = "B", terms = "crt_min0 + is_agent_first_turn"),
  list(name = "B2d", sample = "B", terms = "crt_min0 + is_agent_first_turn + wt_min")
)

# Covariate labels for the table, looked up BY NAME (so order cannot break).
# Any variable without an entry prints under its raw column name.
LABELS <- c(
  crt_min                = "Customer RT (min)",
  crt_min0               = "Customer RT (min, 0 if first turn)",
  wt_min                 = "Waiting time (min)",
  first_msg_sentiment    = "First msg sentiment",
  first_msg_number_words = "First msg words",
  is_agent_first_turn    = "Agent's first turn",
  # --- labels for columns not currently in CONTROLS, ready to use ---
  n_messages                     = "N messages in turn",
  session_age                    = "Session age (sec)",
  session_queue_time             = "Queue time (sec)",
  session_arrival_rank           = "Session arrival rank",
  n_prior_agent_replies          = "Prior agent replies",
  time_since_agent_last_replied  = "Time since agent last replied",
  stickiness                     = "Stickiness",
  sentiment_positive             = "Turn sentiment positive",
  sentiment_negative             = "Turn sentiment negative",
  first_msg_number_chars         = "First msg chars",
  first_msg_duration             = "First msg typing time",
  session_is_first_conv          = "Visitor's first conversation",
  session_workload_at_assignment = "Workload at assignment"
)
# ===========================================================================
# =====================  END OF THE EDIT ZONE  ==============================
# ===========================================================================


A_FILE <- "df_model_h7_A_22_11_2026.csv"
B_FILE <- "df_model_h7_B_22_11_2026.csv"
OUT    <- "tables/table_h7_simple_22_11_2026"

# Columns read from the CSVs: the fixed ones the script derives from, plus
# whatever CONTROLS asks for. Built automatically, so adding a control needs
# no second edit.
NEED <- unique(c("choice_set", "chosen", "id_rep", "customer_response_time",
                 "waiting_time", "is_agent_first_turn", CONTROLS))

read_slim <- function(f) {
  hdr  <- names(read.csv(f, nrows = 1))
  miss <- setdiff(NEED, hdr)
  if (length(miss)) stop("column(s) not in ", f, ": ", paste(miss, collapse = ", "))
  d <- read.csv(f, colClasses = ifelse(hdr %in% NEED, NA, "NULL"))
  d$crt_min  <- d$customer_response_time / 60      # NA on a session's first turn
  d$crt_min0 <- ifelse(is.na(d$crt_min), 0, d$crt_min)
  d$wt_min   <- d$waiting_time / 60
  d[order(d$choice_set), ]
}

cat("reading samples...\n")
A <- read_slim(A_FILE); B <- read_slim(B_FILE)
cat(sprintf("A: %s rows / %s sets | B: %s rows / %s sets\n",
    format(nrow(A), big.mark = ","), format(length(unique(A$choice_set)), big.mark = ","),
    format(nrow(B), big.mark = ","), format(length(unique(B$choice_set)), big.mark = ",")))

ctrl    <- paste(CONTROLS, collapse = " + ")
samples <- list(A = A, B = B)
run     <- function(spec) fit_cl(paste(spec$terms, "+", ctrl),
                                 samples[[spec$sample]], spec$name)

cat("\ncontrols: ", ctrl, "\n\nfitting:\n", sep = "")
R  <- setNames(lapply(MODELS,       run), sapply(MODELS,       `[[`, "name"))
# Sample B with an explicit first-turn dummy: coding RT = 0 on a first turn
# otherwise makes those rows look maximally responsive.
Rx <- setNames(lapply(MODELS_EXTRA, run), sapply(MODELS_EXTRA, `[[`, "name"))

sink(paste0(OUT, "_summaries.txt"))
cat("H7, simple specification. Customer RT in MINUTES.\n")
cat("controls: ", ctrl, "\n", sep = "")
cat("SEs clustered by agent (id_rep). flag == 0 only; one chosen row per set.\n")
for (nm in c(names(R), names(Rx))) {
  r <- c(R, Rx)[[nm]]
  cat("\n====================", nm, "====================\n"); print(r$m$formula)
  cat(sprintf("rows %s | sets %s | agent clusters %s\n",
      format(r$m$n, big.mark = ","), format(r$m$nevent, big.mark = ","),
      format(r$G, big.mark = ",")))
  print(coef_table(r)); cat(sprintf("log-likelihood %.1f\n", r$m$loglik[2]))
}
cat("\nB1d / B2d are the sample-B models with an explicit first-turn dummy; they are\n")
cat("not in the main table, which keeps the specification to the terms asked for.\n")
sink()

## Pretty names are written onto the fitted objects, so stargazer picks them up
## BY NAME. Never pass covariate.labels here: that list is positional against
## stargazer's own covariate order (not formula order) and silently mislabels
## every row if it is off by one.
relabel <- function(nm) ifelse(nm %in% names(LABELS), LABELS[nm], nm)
pretty  <- function(m) { names(m$coefficients) <- relabel(names(coef(m))); m }
## the se / p vectors must be renamed too - stargazer matches them BY NAME, and
## leaving the raw names silently drops every standard error and significance star
prettyv <- function(v) { names(v) <- relabel(names(v)); v }

note <- c("Customer RT in minutes. SEs clustered by agent, from the exact conditional-logit stratum scores.",
          "First msg sentiment = first customer message, winsorized to +-3. First msg words = capped at 200.",
          "A = choice sets where every alternative has a defined customer RT (sets kept intact).",
          "B = full flag=0 table with customer RT coded 0 on a session's first turn.",
          "All models exclude flag=1 (Option-3) sets.")
for (fmt in c("text", "latex")) {
  stargazer(lapply(R, function(r) pretty(r$m)), type = fmt,
    out = paste0(OUT, ".", if (fmt == "text") "txt" else "tex"),
    title = "H7: agents prioritize responsive customers - simple specification",
    column.labels = sapply(MODELS, `[[`, "label"),
    dep.var.labels = "Chosen", model.names = FALSE,
    se = lapply(R, function(r) prettyv(r$se)), p = lapply(R, function(r) prettyv(r$p)),
    omit.stat = c("max.rsq", "wald", "lr", "logrank"),
    notes = note, notes.align = "l", digits = 4, no.space = TRUE)
}
cat(sprintf("\nwrote %s.txt / .tex / %s_summaries.txt\n", OUT, OUT))
