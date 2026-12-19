# ==============================
# Filter the Stage 4 table into the sample one model should be estimated on
# ==============================
"""
Reads a Stage 4 table (`df_reg_ready_<date>.csv`) and writes the subset a given
model should run on, keeping the choice sets intact.

Why a script instead of a line of R
-----------------------------------
Dropping rows breaks choice sets, and `clogit` then discards the broken ones
*silently* - the model still prints a number of observations, it just is not the
number you filtered. One rule, written once, applied the same way by every
switch (the rule Stage 4 already uses for the `waiting_time` outliers):

    1. the dropped row is the **chosen** one      -> drop the whole set
    2. the set has only `--min-set-size` rows     -> drop the whole set
       (removing one would leave a single alternative, i.e. no information)
    3. otherwise                                  -> drop just that row
    4. afterwards, re-check for sets that fell below the minimum anyway
       (a 3-row set can lose two rows), because rules 1-2 look at the size
       *before* the removal

A filter on something that is constant within a set (`flag`) is always a
whole-set drop - there is no row-level case.

Switches
--------
    --require-response-time   rows with no `customer_response_time` (the turn
                              opens the session, so the agent never waited for
                              it: `is_agent_first_turn == 1`)
    --require COL             the same for any column: drop rows where COL is
                              empty (repeatable)
    --flag0-only              keep only `flag == 0` sets (CLAUDE.md Known Issue
                              #11: on flag == 1 sets FCFS and stickiness are
                              determined by definition, not by behaviour)
    --drop-no-chosen          drop sets with no chosen row (clogit drops them
                              anyway, but then your N is a surprise)
    --min-set-size N          minimum alternatives per set (default 2)

Usage
-----
    python src/filter_for_models.py --require-response-time
    python src/filter_for_models.py --flag0-only --out df_model_flag0.csv
    python src/filter_for_models.py --require-response-time --flag0-only
    python src/filter_for_models.py --require time_since_agent_last_replied --dry-run
    python src/filter_for_models.py --input df_reg_ready_14_10_2026.csv --flag0-only

Every run prints how many rows and sets each step removed, so the N in the paper
can be traced back to the switches that produced it.
"""

import argparse
import glob
import os
import re
import sys
from datetime import datetime

import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root


def log(msg=""):
    print(msg, flush=True)


def newest_reg_ready() -> str:
    files = glob.glob("df_reg_ready_*.csv")
    if not files:
        sys.exit("No df_reg_ready_*.csv in the repo root - run Stage 4 first.")

    def key(p):
        m = re.search(r"(\d{2})_(\d{2})_(\d{4})", p)
        return (
            datetime(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            if m
            else datetime.min,
            os.path.getmtime(p),
        )

    return max(files, key=key)


def describe(df: pd.DataFrame, label: str) -> None:
    sets = df.groupby("choice_set")["chosen"].agg(["size", "sum"])
    log(
        f"   {label:<22} {len(df):>10,} rows  {len(sets):>9,} sets  "
        f"mean {sets['size'].mean():.2f} alt/set  "
        f"{int((sets['sum'] == 0).sum()):,} no-chosen"
    )


def enforce_set_rules(df: pd.DataFrame, min_set_size: int) -> pd.DataFrame:
    """Drop sets left with fewer than `min_set_size` alternatives."""
    size = df.groupby("choice_set")["chosen"].transform("size")
    small = size < min_set_size
    if small.any():
        log(
            f"      re-check: {df.loc[small, 'choice_set'].nunique():,} sets fell below "
            f"{min_set_size} alternatives -> dropped ({int(small.sum()):,} rows)"
        )
        df = df[~small].copy()
    return df


def apply_row_filter(
    df: pd.DataFrame, bad: pd.Series, label: str, min_set_size: int
) -> pd.DataFrame:
    """Remove the rows flagged by `bad`, repairing the choice sets (rules 1-4)."""
    n_bad = int(bad.sum())
    log(f"\n   [{label}] {n_bad:,} rows flagged ({100 * bad.mean():.2f}%)")
    if not n_bad:
        return df

    size = df.groupby("choice_set")["chosen"].transform("size")
    chosen_bad = bad & (df["chosen"] == 1)
    small_bad = bad & (size <= min_set_size) & ~chosen_bad

    # The two reasons overlap at set level (a 2-row set can have a flagged chosen
    # row *and* a flagged competitor), so report them as a disjoint split: the
    # chosen rule first, then the sets only the size rule takes.
    kill_chosen = pd.Index(df.loc[chosen_bad, "choice_set"].unique())
    kill_small = pd.Index(df.loc[small_bad, "choice_set"].unique()).difference(kill_chosen)
    kill = kill_chosen.union(kill_small)
    killed = df["choice_set"].isin(kill)
    log(
        f"      whole sets dropped: {len(kill):,} "
        f"({len(kill_chosen):,} because the flagged row is the chosen one, "
        f"{len(kill_small):,} more because the set has only {min_set_size} rows) "
        f"= {int(killed.sum()):,} rows"
    )
    single = bad & ~killed
    log(f"      single rows dropped from surviving sets: {int(single.sum()):,}")

    df = df[~(killed | bad)].copy()
    return enforce_set_rules(df, min_set_size)


def apply_set_filter(
    df: pd.DataFrame, bad_sets: pd.Index, label: str, min_set_size: int
) -> pd.DataFrame:
    """Remove whole sets (for conditions that are constant within a set)."""
    killed = df["choice_set"].isin(bad_sets)
    log(
        f"\n   [{label}] {len(bad_sets):,} sets dropped whole "
        f"({int(killed.sum()):,} rows, {100 * killed.mean():.2f}%)"
    )
    df = df[~killed].copy()
    return enforce_set_rules(df, min_set_size)


def main():
    ap = argparse.ArgumentParser(
        description="Filter the Stage 4 table into one model's estimation sample"
    )
    ap.add_argument(
        "--input", default=None, help="Stage 4 table (default: newest df_reg_ready_*.csv)"
    )
    ap.add_argument("--out", default=None, help="output CSV (default: df_model_<tags>_<date>.csv)")
    ap.add_argument(
        "--require-response-time",
        action="store_true",
        help="drop rows with no customer_response_time (is_agent_first_turn == 1)",
    )
    ap.add_argument(
        "--require",
        action="append",
        default=[],
        metavar="COL",
        help="drop rows where COL is empty (repeatable)",
    )
    ap.add_argument(
        "--flag0-only", action="store_true", help="keep only flag == 0 choice sets"
    )
    ap.add_argument(
        "--drop-no-chosen", action="store_true", help="drop sets with no chosen row"
    )
    ap.add_argument("--min-set-size", type=int, default=2)
    ap.add_argument(
        "--dry-run", action="store_true", help="report the effect, write nothing"
    )
    args = ap.parse_args()

    in_path = args.input or newest_reg_ready()
    if not os.path.exists(in_path):
        sys.exit(f"Missing input: {in_path}")

    tags = []
    if args.require_response_time:
        tags.append("resp")
    tags += [c[:12] for c in args.require]
    if args.flag0_only:
        tags.append("flag0")
    if args.drop_no_chosen:
        tags.append("chosen")
    if args.min_set_size != 2:
        tags.append(f"size{args.min_set_size}")
    if not tags:
        sys.exit(
            "No filter requested - nothing to do. Pick at least one switch "
            "(--require-response-time, --require COL, --flag0-only, --drop-no-chosen, "
            "--min-set-size N); see --help."
        )
    out_path = args.out or (
        f"df_model_{'_'.join(tags)}_{datetime.today().strftime('%d_%m_%Y')}.csv"
    )

    log("\n==============================")
    log("FILTER FOR MODELS")
    log("==============================")
    log(f"input : {in_path}")
    log(f"output: {out_path}{'  (dry run - nothing written)' if args.dry_run else ''}")
    log(f"filters: {', '.join(tags)}; min set size {args.min_set_size}\n")

    df = pd.read_csv(in_path)
    df.columns = df.columns.str.strip()
    for col in ("choice_set", "chosen"):
        if col not in df.columns:
            sys.exit(f"{in_path} has no `{col}` column - is it a Stage 4 table?")
    describe(df, "input")

    # The minimum set size is a filter of its own: apply it before the rest so
    # every later count is reported against a table that already satisfies it.
    df = enforce_set_rules(df, args.min_set_size)

    if args.flag0_only:
        if "flag" not in df.columns:
            sys.exit("--flag0-only needs the `flag` column")
        per_set = df.groupby("choice_set")["flag"].max()
        df = apply_set_filter(
            df, per_set.index[per_set == 1], "flag0-only", args.min_set_size
        )
        describe(df, "after flag0-only")

    row_filters = []
    if args.require_response_time:
        col = "is_agent_first_turn"
        if col not in df.columns:
            sys.exit(
                "--require-response-time needs `is_agent_first_turn`, which is written "
                "by Stage 4. Re-run src/stage_4_analysis_prep.py to get it."
            )
        row_filters.append(("require-response-time", df[col] == 1))
    for c in args.require:
        if c not in df.columns:
            sys.exit(f"--require {c}: no such column in {in_path}")
        row_filters.append((f"require {c}", df[c].isna()))

    for label, bad in row_filters:
        df = apply_row_filter(df, bad.reindex(df.index, fill_value=False), label, args.min_set_size)
        describe(df, f"after {label}")

    if args.drop_no_chosen:
        per_set = df.groupby("choice_set")["chosen"].sum()
        df = apply_set_filter(
            df, per_set.index[per_set == 0], "drop-no-chosen", args.min_set_size
        )
        describe(df, "after drop-no-chosen")

    log("")
    describe(df, "FINAL")
    if args.dry_run:
        log("\ndry run - no file written")
        return
    df.to_csv(out_path, index=False)
    log(f"\nwrote {out_path}  ({len(df):,} rows x {df.shape[1]} cols)")
    log("In R:  df <- read.csv('" + out_path + "')")


if __name__ == "__main__":
    main()
