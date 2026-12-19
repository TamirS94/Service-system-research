# ---------------------------------------------------------------------------
# tables.R - build conditional-logit tables from a list of specifications.
#
# Usage from the notebook:
#
#   source("src/tables.R")
#   df <- load_reg_data()                     # the 86-column file
#
#   reg_table(c("waiting_time_minutes",
#               "waiting_time_minutes + sentiment"),
#             file = "my_table", cluster = TRUE)
#
# One string = one model = one column of the table.
# "chosen ~", the controls and "strata(choice_set)" are added automatically.
# ---------------------------------------------------------------------------

library(survival)
library(stargazer)

TABLE_DIR <- "tables"                        # where reg_table() writes .txt/.tex
DATA_FILE <- "df_reg_ready_14_11_2026.csv"   # 99 columns; first_msg_* controls, the
                                             # session_words_so_far_* and
                                             # active_concurrency_5/8/10/12/15min columns
CONTROLS  <- "first_msg_number_words + first_msg_sentiment"

# Row labels used in the .tex file only (the .txt keeps the raw column names,
# which is easier when debugging). Edit freely; keys are column names.
PRETTY <- list(
  "waiting_time_squared_minutes"     = "Waiting time squared (min$^2$)",
  "waiting_time_minutes"             = "Waiting time (min)",
  "session_progress_pct_all_msg"     = "Session progress",
  "session_progress_left_all_msg"    = "Messages left in session",
  "session_words_so_far_customers"   = "Words so far (customer)",
  "session_words_so_far_all_msg"     = "Words so far (both sides)",
  "session_words_so_far_agent"       = "Words so far (agent)",
  "msgs_so_far_customers"            = "Messages so far (customer)",
  "msgs_so_far_all"                  = "Messages so far (both sides)",
  "first_msg_number_words_raw"       = "Words in first message (uncapped)",
  "first_msg_number_words"           = "Words in first message",
  "first_msg_sentiment_raw"          = "Sentiment of first message (uncapped)",
  "first_msg_sentiment"              = "Sentiment of first message",
  "number_words_raw"                 = "Words in turn (uncapped)",
  "number_words"                     = "Words in turn",
  "sentiment_raw"                    = "Sentiment of turn (uncapped)",
  "sentiment_negative"               = "Negative turn (dummy)",
  "sentiment_positive"               = "Positive turn (dummy)",
  "sentiment"                        = "Sentiment of turn",
  "active_concurrency_15min"         = "Active load (15 min)",
  "active_concurrency_12min"         = "Active load (12 min)",
  "active_concurrency_10min"         = "Active load (10 min)",
  "active_concurrency_8min"          = "Active load (8 min)",
  "active_concurrency_5min"          = "Active load (5 min)",
  "session_arrival_rank"             = "Session arrival rank in set",
  "session_queue_time"               = "Queue time before assignment (s)",
  "session_age"                      = "Session age at choice moment (s)",
  "n_prior_agent_replies"            = "Prior agent replies in session",
  "stickiness"                       = "Stickiness (agent's previous session)",
  "n_messages"                       = "Messages in turn",
  "FCFS"                             = "FCFS (longest waiting)",
  "customer_rt_min0"                 = "Customer RT (min, 0 on first turn)",
  "customer_rt_min"                  = "Customer RT (min)"
)


# Load the regression table and add the derived columns the models use.
load_reg_data <- function(path = DATA_FILE) {
  cat("reading", path, "...\n")
  d <- read.csv(path)
  d$waiting_time_minutes         <- d$waiting_time / 60
  d$waiting_time_squared_minutes <- d$waiting_time_minutes ^ 2
  # Messages written so far, up to and including this turn. `total` and `left`
  # are both look-ahead, but the session's future length cancels in the
  # subtraction - what is left is index_of_first_pending + n_messages, which the
  # agent can see at T. So unlike session_progress_pct_*, these are clean.
  d$msgs_so_far_customers <- d$session_progress_total_customers -
                             d$session_progress_left_customers
  d$msgs_so_far_all       <- d$session_progress_total_all_msg -
                             d$session_progress_left_all_msg
  cat("rows:", format(nrow(d), big.mark = ","),
      " choice sets:", format(length(unique(d$choice_set)), big.mark = ","),
      " columns:", ncol(d), "\n")
  d
}


# Fit one specification. `spec` is the right-hand side, e.g. "waiting_time_minutes + sentiment".
fit_spec <- function(spec, data, controls = CONTROLS, cluster = FALSE) {
  rhs <- spec
  if (nzchar(controls)) rhs <- paste(rhs, "+", controls)
  rhs <- paste(rhs, "+ strata(choice_set)")
  # Robust (clustered) variance needs method="efron"; with exactly one chosen row
  # per choice set this gives coefficients identical to the default exact method.
  if (cluster) {
    rhs    <- paste(rhs, "+ cluster(id_rep)")
    method <- "efron"
  } else {
    method <- "exact"
  }
  f <- as.formula(paste("chosen ~", rhs))
  cat("  fitting:", deparse(f, width.cutoff = 500), "\n")
  clogit(f, data = data, method = method)
}


# Replace raw column names with the PRETTY labels.
#
# Only the **row label** - the text before the first & - is rewritten. A global
# gsub over every line also rewrote the arguments of \label{} and \caption{} and
# the column headers, so `label = "tab:sentiment_progress"` came out as
# \label{tab:Sentiment of turn (summed)_progress} and every \ref to it broke.
texify <- function(lines) {
  has_amp <- grepl("&", lines)
  if (!any(has_amp)) return(lines)

  lab  <- sub("&.*$", "", lines[has_amp])
  rest <- substring(lines[has_amp], nchar(lab) + 1L)

  # stargazer escapes underscores for LaTeX, so match both spellings. Longest
  # key first, so "sentiment_raw" is not clobbered by "sentiment".
  for (k in names(PRETTY)[order(-nchar(names(PRETTY)))]) {
    esc <- gsub("_", "\\_", k, fixed = TRUE)
    lab <- gsub(esc, PRETTY[[k]], lab, fixed = TRUE)
    if (esc != k) lab <- gsub(k, PRETTY[[k]], lab, fixed = TRUE)
  }

  # Interaction rows read "A:B"; show them as "A x B". Skipped where the label
  # holds a LaTeX command (backslash + letter), which keeps "\\textit{Note:}"
  # alone; an escaped underscore is backslash + "_", so it does not count.
  ix <- grepl(":", lab) & !grepl("\\\\[A-Za-z]", lab)
  lab[ix] <- gsub(":", " $\\times$ ", lab[ix], fixed = TRUE)

  lines[has_amp] <- paste0(lab, rest)
  lines
}


# The row labels the control variables carry in the .tex file: their PRETTY
# label, or - with none - the raw column name as stargazer escapes it.
# `controls` is one "a + b" string per column; the union is what the table shows.
control_labels <- function(controls) {
  v <- unlist(strsplit(controls[nzchar(controls)], "+", fixed = TRUE))
  v <- unique(trimws(v))
  v <- v[nzchar(v)]
  if (!length(v)) return(character(0))
  vapply(v, function(x) if (is.null(PRETTY[[x]]))
                          gsub("_", "\\_", x, fixed = TRUE)
                        else PRETTY[[x]],
         character(1), USE.NAMES = FALSE)
}


#' Apply the table format the advisor asked for (2026-11-28).
#'
#' Four edits to stargazer's LaTeX output, all mechanical:
#'   1. booktabs rules (\toprule / \midrule / \bottomrule, \cmidrule) in place of
#'      stargazer's doubled \hline.
#'   2. the "Dependent variable:" banner commented out, so the header carries
#'      only the dependent-variable label itself.
#'   3. a "Const" row at the top of the coefficient block. A conditional logit
#'      has no intercept - it is identical across the alternatives of a choice
#'      set, so it cancels out of the conditional likelihood and is never
#'      estimated. The row therefore has nothing to report; see `const`.
#'   4. the control rows moved to the bottom of the coefficient block, under an
#'      italic "Controls:" divider. stargazer orders rows by the order the
#'      covariates first appear across the columns, which can leave a control
#'      in the middle of the block.
#'
#' @param tex         stargazer's LaTeX output, one string per line.
#' @param n_models    number of model columns in the table.
#' @param ctrl_labels row labels of the control variables, exactly as they
#'   appear in the .tex file (i.e. after `texify()` has run).
#' @param const  "dashes" writes --- in every column, "blank" leaves the row
#'   empty, "none" omits the row.
booktabs_format <- function(tex, n_models, ctrl_labels = character(0),
                            const = c("dashes", "blank", "none")) {
  const <- match.arg(const)
  amps  <- strrep(" &", n_models)

  # ---- 1. rules ----------------------------------------------------------
  # stargazer writes exactly six \hline lines: a doubled rule at the top, one
  # before the coefficients, one before the fit statistics, and a doubled rule
  # at the bottom. Any other count means stargazer changed its layout, and
  # cutting at the wrong line would silently wreck the table - so leave the
  # rules alone and say so.
  hl <- grep("\\\\hline", tex)
  if (length(hl) != 6) {
    warning("expected 6 \\hline lines, found ", length(hl),
            "; left the rules as stargazer wrote them")
  } else {
    tex[hl[1]] <- "\\toprule"
    tex[hl[3]] <- "\\midrule"
    tex[hl[4]] <- "\\bottomrule"                  # above the fit statistics
    tex[hl[5]] <- "\\bottomrule \\\\[-1.8ex]"     # above the note
    tex <- tex[-c(hl[2], hl[6])]                  # the two duplicate rules
  }
  tex <- sub("\\cline{", "\\cmidrule{", tex, fixed = TRUE)

  # ---- 2. the header ------------------------------------------------------
  # Comment out the "Dependent variable:" banner, leaving the label itself.
  i <- grep("\\\\textit\\{Dependent variable:\\}", tex)
  if (length(i)) tex[i] <- paste("%", tex[i])

  # stargazer puts \cline directly under that banner, i.e. ABOVE the label. With
  # the banner commented out that renders a short rule hanging under \toprule.
  # The rule belongs under the label, separating it from the column numbers.
  cm <- grep("^\\\\cmidrule\\{", tex)[1]
  if (!is.na(cm) && cm < length(tex) &&
      grepl("\\\\multicolumn\\{[0-9]+\\}\\{c\\}", tex[cm + 1L]))
    tex[c(cm, cm + 1L)] <- tex[c(cm + 1L, cm)]

  # Drop stargazer's negative-space prefixes from the header rows: with the
  # doubled rules gone there is no extra space left to pull back.
  mid <- grep("^\\\\midrule$", tex)[1]
  top <- grep("^\\\\toprule$", tex)[1]
  if (!is.na(mid) && !is.na(top) && mid > top + 1L) {
    h <- (top + 1L):(mid - 1L)
    tex[h] <- sub("^\\\\\\\\\\[-1\\.8ex\\]", "", tex[h])
  }

  # ---- 3. the Const row --------------------------------------------------
  mid <- grep("^\\\\midrule$", tex)[1]
  if (const != "none" && !is.na(mid)) {
    row <- if (const == "dashes")
             paste0("Const", paste(rep(" & ---", n_models), collapse = ""), " \\\\")
           else
             paste0("Const", amps, " \\\\")
    tex <- append(tex, row, after = mid)
  }

  # ---- 4. controls to the bottom of the coefficient block -----------------
  # The coefficient block runs from \midrule to the \bottomrule above the fit
  # statistics (the other \bottomrule carries a trailing \\, so the anchored
  # pattern cannot match it).
  mid <- grep("^\\\\midrule$",    tex)[1]
  bot <- grep("^\\\\bottomrule$", tex)[1]
  if (length(ctrl_labels) && !is.na(mid) && !is.na(bot) && bot > mid + 1L) {
    block <- tex[(mid + 1L):(bot - 1L)]
    lab   <- trimws(sub("&.*$", "", block))
    # Each estimate line is followed by its standard-error line, which carries
    # no label (no.space = TRUE keeps the two adjacent).
    hit <- which(lab %in% ctrl_labels)
    idx <- sort(unique(c(hit, hit + 1L)))
    idx <- idx[idx <= length(block)]
    if (length(hit)) {
      tex <- c(tex[seq_len(mid)],
               block[-idx],
               paste0("\\textit{Controls}:", amps, " \\\\"),
               block[idx],
               tex[bot:length(tex)])
    }
  }
  tex
}


#' Build a conditional-logit table.
#'
#' @param specs    character vector; one right-hand side per column. The rows of
#'   the table come out in the order the terms first appear across the columns,
#'   so write an interaction out as "a + b + a:b" when the rows should read
#'   a, b, a x b - "a * b" puts b straight after a.
#' @param data     the data frame (default: `df` from the notebook), or a list of
#'   data frames with one per spec, when the columns are estimated on different
#'   samples (e.g. H7: sample A in column 1, sample B in columns 2-3).
#' @param controls variables added to the models. One string applies to every
#'   column; a vector of one string per spec gives each column its own controls,
#'   so `c("", CONTROLS, CONTROLS)` leaves column (1) as the bare effect. "" is
#'   no controls.
#' @param cluster  TRUE for standard errors clustered by agent (id_rep).
#' @param file     base name for output; writes <file>.txt and <file>.tex.
#' @param title    table title.
#' @param names    optional column headers, one per spec.
#' @param omit.stat extra stargazer stat rows to drop, e.g.
#'   c("rsq", "max.rsq", "lr", "logrank"). Shortens a table that will not fit.
#' @param font.size "small" (default), "footnotesize" or "scriptsize".
#' @param placement LaTeX float specifier. "!htbp" (default) lets it drift;
#'   "t" pins it to the top of a page; "H" needs \usepackage{float} and forces
#'   it exactly where the \input sits, at the cost of white space.
#' @param style    "booktabs" (default) is the advisor's format: booktabs rules,
#'   a Const row, and the controls grouped under a "Controls:" divider. Needs
#'   \usepackage{booktabs} in the LaTeX preamble. "plain" is stargazer's own
#'   layout.
#' @param const    the Const row under style = "booktabs": "dashes" (default)
#'   writes ---, "blank" leaves it empty, "none" drops the row. A conditional
#'   logit has no intercept, so there is no number to put there.
#' @param resize    TRUE (default) wraps the tabular in \resizebox{\textwidth}{!}{...} so a
#'   wide table is scaled to the text width. Needs \usepackage{graphicx}.
#' @return the list of fitted models (invisibly), so you can inspect them.
reg_table <- function(specs,
                      data      = get("df", envir = .GlobalEnv),
                      controls  = CONTROLS,
                      cluster   = FALSE,
                      file      = NULL,
                      title     = "",
                      names     = NULL,
                      label     = "",
                      omit.stat = NULL,
                      font.size = "small",
                      placement = "!htbp",
                      style     = c("booktabs", "plain"),
                      const     = c("dashes", "blank", "none"),
                      resize    = TRUE) {

  stopifnot(is.character(specs), length(specs) >= 1)
  if (!is.null(names) && length(names) != length(specs))
    stop("`names` must have one entry per spec (", length(specs), ")")
  style <- match.arg(style)
  const <- match.arg(const)

  # One controls string per column. A single string is recycled, which is what
  # every existing call passes; a vector must line up with the specs.
  controls <- as.character(controls)
  if (!length(controls)) controls <- ""
  if (length(controls) != 1L && length(controls) != length(specs))
    stop("`controls` must be one string, or one per spec (", length(specs), ")")
  controls <- rep(controls, length.out = length(specs))

  # One data frame per column. A single data frame is recycled (every existing
  # call); a list must line up with the specs.
  datas <- if (is.data.frame(data)) list(data) else data
  if (length(datas) != 1L && length(datas) != length(specs))
    stop("`data` must be one data frame, or a list with one per spec (",
         length(specs), ")")
  datas <- rep(datas, length.out = length(specs))

  t0 <- Sys.time()
  models <- Map(function(s, ctl, d) fit_spec(s, data = d, controls = ctl,
                                             cluster = cluster),
                specs, controls, datas)
  # stargazer looks the models up by name; a named list confuses it.
  names(models) <- NULL

  # With cluster=TRUE, model$var is the robust (agent-clustered) covariance matrix.
  # Passing the SEs explicitly makes stargazer recompute the stars from them; when
  # cluster=FALSE these are the ordinary SEs, i.e. exactly stargazer's default.
  ses  <- lapply(models, function(m) sqrt(diag(if (cluster) m$var else vcov(m))))
  # Keep the note free of underscores and brackets; stargazer mangles them.
  note <- if (cluster) paste("Standard errors clustered by agent over",
                             length(unique(unlist(lapply(datas, `[[`, "id_rep")))),
                             "agents.")
          else         "Standard errors not clustered."
  # Each extra note string becomes one more line under the table.
  if (style == "booktabs" && const != "none")
    note <- c(note,
              "No intercept: it is differenced out within the choice sets.")
  # The LR and score tests are not robust, so they would contradict the clustered
  # SEs in the same column. Only the Wald test uses the clustered covariance.
  # Anything the caller asks to drop is added on top.
  drop_stat <- unique(c(if (cluster) c("lr", "logrank"), omit.stat))
  if (!length(drop_stat)) drop_stat <- NULL

  # Under style = "booktabs" the header keeps one line only, so it has to read
  # as the quantity being modelled rather than as a variable name.
  dep.var <- if (style == "booktabs") "P(Chosen)" else "Chosen"

  # stargazer must be called with `models` as a plain symbol: routing it through
  # do.call() inlines the fitted objects into the call and breaks its name lookup.
  sg <- function(type, out = NULL, ...)
    stargazer(models, se = ses, type = type, out = out,
              title = title, dep.var.labels = dep.var,
              column.labels = names, model.numbers = is.null(names),
              no.space = TRUE, align = FALSE, omit.stat = drop_stat,
              notes = note, notes.align = "l", ...)

  sg("text")                                           # printed to the console

  if (!is.null(file)) {
    # Tables go to tables/ unless the name already includes a folder.
    if (dirname(file) == ".") file <- file.path(TABLE_DIR, file)
    dir.create(dirname(file), showWarnings = FALSE, recursive = TRUE)
    sg("text", out = paste0(file, ".txt"))
    tex <- texify(capture.output(sg("latex", header = FALSE,
                                    font.size = font.size, label = label,
                                    table.placement = placement)))
    if (style == "booktabs")
      tex <- booktabs_format(tex, n_models = length(specs),
                             ctrl_labels = control_labels(controls),
                             const = const)
    # \resizebox scales the tabular to the text width. It must wrap the tabular
    # only - putting the caption inside it would scale the caption text too.
    if (resize) {
      b <- grep("^\\s*\\\\begin\\{tabular\\}", tex)[1]
      e <- grep("^\\s*\\\\end\\{tabular\\}",   tex)[1]
      if (is.na(b) || is.na(e))
        warning("resize: could not find the tabular; wrote it unscaled")
      else
        tex <- append(append(tex, "}", after = e), "\\resizebox{\\textwidth}{!}{%",
                      after = b - 1L)
    }
    writeLines(tex, paste0(file, ".tex"))
    cat("\nwrote", paste0(file, ".txt"), "and", paste0(file, ".tex"), "\n")
  }

  cat("done in", round(difftime(Sys.time(), t0, units = "secs")), "s\n")
  invisible(models)
}


# How often does a variable differ between the alternatives of a choice set?
# A conditional logit only learns from sets where it varies.
varies_in_sets <- function(vars, data = get("df", envir = .GlobalEnv)) {
  for (v in vars) {
    n <- tapply(data[[v]], data$choice_set, function(x) length(unique(x)))
    cat(sprintf("%-32s varies in %5.1f%% of sets (%s of %s)\n",
                v, 100 * mean(n > 1), format(sum(n > 1), big.mark = ","),
                format(length(n), big.mark = ",")))
  }
}
