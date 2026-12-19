# ---------------------------------------------------------------------------
# h7_table.R - the H7 table as Galit wrote it, in the 28/11 table format.
#
#   H7: service agents prioritize customers who are responsive to them.
#   Measure: customer RT = how long the agent waited for the customer's answer
#   (customer_response_time, Stage 4 #15), in minutes.
#
# Columns:
#   (A)               sample A (no first-turn rows), RT as a main effect
#   (B)               sample B (first turns kept, RT = 0 there), RT enters ONLY
#                     as an interaction with session progress (pct msgs)
#   (B) + wait time   the same, plus waiting time
#
# Samples (both flag == 0, one chosen row per set), built by filter_for_models.py:
#   A = df_model_h7_A_22_11_2026.csv   (--require-response-time --flag0-only --drop-no-chosen)
#   B = df_model_h7_B_22_11_2026.csv   (--flag0-only --drop-no-chosen)
#
# Run from the repo root:  Rscript src/h7_table.R
# ---------------------------------------------------------------------------

source("src/tables.R")

read_h7 <- function(path) {
  cat("reading", path, "...\n")
  d <- read.csv(path)
  d$customer_rt_min      <- d$customer_response_time / 60       # NA on first turns
  d$customer_rt_min0     <- ifelse(is.na(d$customer_rt_min), 0, d$customer_rt_min)
  d$waiting_time_minutes <- d$waiting_time / 60
  cat("rows:", format(nrow(d), big.mark = ","),
      " choice sets:", format(length(unique(d$choice_set)), big.mark = ","), "\n")
  d
}

h7_A <- read_h7("df_model_h7_A_22_11_2026.csv")
h7_B <- read_h7("df_model_h7_B_22_11_2026.csv")

# Sample A has no first-turn rows, so customer RT is defined on every row.
stopifnot(!anyNA(h7_A$customer_rt_min))

reg_table(
  c("customer_rt_min",
    "session_progress_pct_all_msg + customer_rt_min0:session_progress_pct_all_msg",
    "session_progress_pct_all_msg + customer_rt_min0:session_progress_pct_all_msg + waiting_time_minutes"),
  data    = list(h7_A, h7_B, h7_B),
  names   = c("(A)", "(B)", "(B) + wait time"),
  cluster = TRUE,
  resize  = TRUE,
  title   = "H7: agents prioritize customers who are responsive to them",
  label   = "tab:h7",
  file    = paste0("table_h7_", format(Sys.Date(), "%d_%m_%Y"))
)
