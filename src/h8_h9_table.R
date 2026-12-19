# ---------------------------------------------------------------------------
# h8_h9_table.R - H8 and H9 in one table, in the format of the 28/11 tables
# (same as the H5 "sentiment x active load" table: not clustered, resized).
#
#   H8: agents prioritize customers who have waited longer (FCFS).
#       Measure: WT = waiting_time, in minutes.
#   H9: the same, mostly at the end/start of the conversation (wording as in
#       Galit's text) - WT interacted with session progress.
#
# Columns:
#   (1) WT                                    H8
#   (2) WT + session progress
#   (3) WT + session progress + WT x progress H9
#   (4) FCFS dummy + progress + FCFS x progress   FCFS measured as "longest
#       waiting alternative in the set" instead of minutes
#
# Sample: the full Stage 4 table (all rows, flag = 0 and flag = 1), as in H3/H5.
#
# Run from the repo root:  Rscript src/h8_h9_table.R
# ---------------------------------------------------------------------------

source("src/tables.R")

df <- load_reg_data()          # DATA_FILE in tables.R; adds waiting_time_minutes

reg_table(
  c("waiting_time_minutes",
    "waiting_time_minutes + session_progress_pct_all_msg",
    "waiting_time_minutes + session_progress_pct_all_msg + waiting_time_minutes:session_progress_pct_all_msg",
    "FCFS + session_progress_pct_all_msg + FCFS:session_progress_pct_all_msg"),
  data  = df,
  title = "Waiting time and FCFS, interacted with session progress",
  label = "tab:h8_h9",
  file  = paste0("table_h8_h9_waiting_", format(Sys.Date(), "%d_%m_%Y"))
)
