# ==============================
# Stage 4 - Analysis prep: filter the choice-set table & build the choice covariates
# ==============================
"""
Turns the Stage 3 choice-set table (`df_choicesets_<date>.csv`) into a
regression-ready table for the conditional logit (`clogit(chosen ~ ... +
strata(choice_set))`).

What it does
------------
1. **Drops uninformative choice sets** - keeps only sets with **more than one
   alternative row**. A one-alternative stratum contributes a likelihood of
   exactly 1 to a conditional logit, i.e. zero information (CLAUDE.md Known
   Issue #9: ~65% of the raw table). Vectorized equivalent of::

       df_filt = df.groupby('choice_set').agg({'id_session':'count'})
       df_filt = df_filt[df_filt['id_session'] > 1]
       df_reg  = df[df['choice_set'].isin(df_filt.index)]

   **`waiting_time` outliers** are removed right after that filter (global P99
   over the size-filtered rows; a chosen outlier or an outlier in a 2-row set
   drops the whole set, otherwise only the outlier row goes), and the size
   filter is re-applied. This runs *before* FCFS so a partial removal can never
   leave a set without its FCFS row or with a stale `set_size`.

2. **`stickiness`** - inertia / state dependence. `1` on the alternative that is
   the session the agent replied to at their **previous reply**, whether or not
   they stay with it now. Defined for *every* alternative (not only the chosen
   one) - a covariate that only ever marked the chosen row would predict the
   outcome perfectly and be useless in a clogit. Companion columns:
   `stickiness_streak` (how many consecutive replies the agent had already made
   to that session - "and so on and on") and `prev_reply_gap` (seconds since the
   agent's previous reply, so a "previous" reply from a shift two days ago can be
   excluded).

   The lag comes from the **event stream**, not from the choice-set table: the
   agent's previous *reply* may have been a reply that Stage 2 never turned into
   a choice moment (only one session concurrent), or the chosen row of a
   no-chosen set. Post-unification, two agent-timeline-consecutive type-2 rows to
   the same session are always separated by a visitor turn (Stage 1 would have
   merged them otherwise), so a streak really is "the agent kept coming back to
   this session turn after turn".

3. **`FCFS`** - first come, first served. `1` on the alternative whose customer
   has been waiting longest at the choice moment, i.e. the one FIFO says to
   answer. Basis is `waiting_time` (max), which on a normal alternative is
   exactly `argmin(end_time)` = the customer who sent first; it differs only on
   Option-3 rows (`flag == 1`, chosen), where the pipeline deliberately measures
   from the genuine reply rather than from an already-answered message. Use
   `--fcfs-basis end_time` for the literal earliest-message version.
   `fcfs_rank` = 1 for that alternative, 2 for the next longest wait, etc.

4. **`session_progress_left_customers`** - how many **customer** messages that session still has
   left after this turn, until the session ends. `0` = this turn contains the
   session's last customer message. Companions: `session_progress_total_customers` (customer
   messages in the whole session) and `session_progress_pct_customers` (share of the
   session's customer messages completed as of this turn).
   NOTE: this looks into the future of the choice moment - the agent cannot know
   it. Treat it as a descriptive / segmentation variable, not as a clean control.

5. **`session_progress_left_all_msg`** - the same idea over **all** messages, both sides: how
   many events of any type (customer messages *and* agent replies) the session
   still has after this turn - 4 more customer messages + 2 more agent replies
   = 6. `session_progress_pct_all_msg` is the matching share of the whole conversation
   that is done as of this turn (0.7 = 70% through) and `session_progress_total_all_msg` the
   session's total message count. Look-ahead as well.

6. **`number_words` truncation** - a turn (= a choice-set row) with more than
   `--words-cap` (200) words counts as 200. The cap is on the row's
   `number_words`, which is Stage 3's SUM over the pending turn, so every row ends
   up at most 200. The untouched total is kept as `number_words_raw`.

7. **`sentiment` truncation** - a turn with a summed `sentiment` outside
   [`-sentiment-cap`, `+sentiment-cap`] (default **-3 .. +3**) is pulled to the
   bound (winsorizing - no row is dropped). The cap is on the row's `sentiment`,
   which is Stage 3's SUM over the pending turn, so the cap is a property of the
   turn, not of the individual messages inside it. The bound is hardcoded rather
   than re-estimated per run so coefficients stay comparable across runs, and it
   is justified by the distribution, not by fit (CLAUDE.md Known Issue #14):
   on `df_reg_ready_03_10_2026.csv` -3 / +3 are exactly the 1st / 99th
   percentile of the row-level `sentiment` (raw range -34 .. +16; 13,240 rows =
   0.97% affected). The step prints the empirical percentiles so a drift away
   from +-3 is visible. The untouched value is kept as `sentiment_raw`.

8. **`sentiment_type_turn`** - `sentiment_type` for the whole pending turn. Stage 3
   sums `sentiment` over the turn but keeps the *first* message's
   `sentiment_type`, so on multi-message turns the two disagree. Per message the
   type is exactly the sign of `sentiment`, so the turn's type is the sign of the
   summed `sentiment`, in the same codes (1 positive, 2 negative, 3 neutral). The
   original `sentiment_type` column is left as it is.

9. **`sentiment_positive` / `sentiment_negative` / `sentiment_neutral`** - the same
   three categories as 0/1 dummies, one per sign of the turn's summed `sentiment`
   (`> 0`, `< 0`, `== 0`). Mutually exclusive and exhaustive, so exactly one is 1
   on every row and the three sum to 1 - which means **only two of them can enter
   a clogit** (the third is the reference category; all three together are
   perfectly collinear). Identical information to `sentiment_type_turn`, just in
   the form a regression formula wants. Built from the capped `sentiment`, but the
   cap never crosses zero so the raw column gives the same split. Nothing is
   replaced: `sentiment`, `sentiment_raw`, `sentiment_type` and
   `sentiment_type_turn` all stay.

10. **`first_msg_*`** - covariates of each alternative's session taken at its
    **first customer message**: words / chars / lines / typing duration,
    sentiment (+ type and sign dummies; same caps as the turn columns, raw kept
    as `*_raw`) and its clock (`first_msg_hour`, `_day_band`, `_is_night`,
    `_dow`), plus `session_age` (T - first message) and `session_arrival_rank`
    (FCFS by session arrival). Constant per session but different across the
    sessions of a set, so - unlike the choice-moment clock - usable as main
    effects.

11. **`customer_response_time`** - the other side of the clock: the turn's first
    customer message minus the agent's last reply in that session at or before
    it, i.e. how long the **agent** waited for this customer to come back. NA
    when the agent has not replied in that session yet (the turn opens the
    session); `is_agent_first_turn` marks exactly those rows. Dropping rows
    breaks choice sets, so filter with `src/filter_for_models.py`, which
    re-applies the set rules. On a normal (`flag == 0`) row it satisfies
    `customer_response_time + waiting_time == time_since_agent_last_replied`
    exactly, and the step verifies that.

12. **`session_words_so_far_*`** - how many words the conversation holds **as of
    the choice moment**: `_customers` (customer messages up to and including this
    turn), `_agent` (the agent's replies strictly before T, so the reply being
    written at T never counts itself) and `_all_msg` (the two added). The clean,
    no-look-ahead counterpart of `session_words_total`, and alternative-varying,
    so these can be main effects. Counted over the whole session rather than the
    agent's leg - a transferred session's new agent still reads what came before.

13. **`active_concurrency_*min`** - how many of the agent's concurrent sessions
    were still *alive* just before the choice moment: a session counts when any
    message in it, customer or agent, falls in `[T - window, T)`. `workload`
    keeps counting a session from assignment to the generous `chat_end_time`
    stamp even while nothing happens in it; this is the version with a pulse.
    Counted over Stage 2's **full concurrency pool**, so it is `<= workload` by
    construction. Set-level (constant within a stratum) - interactions or sample
    splits only. Windows: 10 min (headline), 5 / 8 / 12 / 15 min as robustness.

14. **`session_*` metadata** - fields of `merged_session.csv` fixed at assignment:
    `session_queue_time`, `session_first_conv` / `session_is_first_conv`,
    `session_origin`, `session_engagement_skill`, `session_id_initiator` /
    `session_initiator_type`, and `session_workload_at_assignment` (Stage 2's
    concurrency mask evaluated at the session's own `queue_exit_time`). Joined
    on (session, the choice set's agent), so a transferred session gets the
    subsession of the agent making this choice. Look-ahead fields are left out,
    with one deliberate exception: `session_words_total` /
    `session_words_visitor` / `session_words_agent`, the session leg's word
    counts (requested after the 2026-11-02 meeting). They sum the whole session,
    so they are descriptive, not clean controls.

Inputs (all read from the repo root, like every other stage)
------------------------------------------------------------
    df_choicesets_<date>.csv       Stage 3 output (newest by default)
    df_exploded_all_data.csv       Stage 2 - maps choice_set -> the reply event_id / agent
    df_1_not_merged_2_merged.csv   Stage 1 - the event stream (lag + session length)
    merged_session.csv             session metadata (queue time, first_conv, ...)

Usage
-----
    python src/stage_4_analysis_prep.py
    python src/stage_4_analysis_prep.py --choicesets df_choicesets_17_08_2026.csv
    python src/stage_4_analysis_prep.py --out df_reg_20_08_2026.csv
    python src/stage_4_analysis_prep.py --drop-no-chosen        # strata with no chosen row
    python src/stage_4_analysis_prep.py --fcfs-basis end_time
    python src/stage_4_analysis_prep.py --words-cap 200 --sentiment-cap 3
"""

import argparse
import glob
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

# Make stdout/stderr UTF-8 so the report never dies on a legacy Windows codepage.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

os.chdir(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)  # repo root (script lives in src/)

DEFAULT_EVENTS = "df_1_not_merged_2_merged.csv"  # Stage 1 output = the event stream
DEFAULT_EXPLODED = "df_exploded_all_data.csv"  # Stage 2 output = choice moments
DEFAULT_SESSIONS = "merged_session.csv"  # session metadata (Stage 2 input)
SHIFT_GAP_SEC = 3600  # a gap this long in an agent's replies ends a shift
WORDS_CAP = 200  # a turn with more words than this counts as this many
SENTIMENT_CAP = 3  # a turn's summed sentiment is clipped to [-this, +this]
# "active concurrency" windows (sec): a concurrent session counts as active when
# it saw any message - customer or agent - within this many seconds before T.
# The first one is the headline column; the others are robustness variants.
ACTIVE_WINDOWS = (600, 300, 480, 720, 900)


def log(msg=""):
    print(msg, flush=True)


def newest_choicesets() -> str:
    files = sorted(glob.glob("df_choicesets_*.csv"), key=os.path.getmtime)
    if not files:
        sys.exit("No df_choicesets_*.csv found in the repo root.")
    return files[-1]


# ------------------------------------------------------------------
# 1. size filter
# ------------------------------------------------------------------
def filter_multi_alternative(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only choice sets with >1 alternative row (informative strata)."""
    sizes = df.groupby("choice_set")["id_session"].transform("size")
    df["set_size"] = sizes.astype("int32")
    keep = df["set_size"] > 1

    n_sets_before = df["choice_set"].nunique()
    out = df.loc[keep].copy()
    n_sets_after = out["choice_set"].nunique()
    log(
        f"   sets  : {n_sets_before:,} -> {n_sets_after:,} "
        f"({n_sets_before - n_sets_after:,} singletons dropped)"
    )
    log(f"   rows  : {len(df):,} -> {len(out):,}")
    log(
        f"   mean alternatives/set: {len(out) / max(n_sets_after, 1):.2f}, "
        f"max {out['set_size'].max()}"
    )
    return out


# ------------------------------------------------------------------
# 2. FCFS
# ------------------------------------------------------------------
def add_fcfs(df: pd.DataFrame, basis: str = "waiting_time") -> pd.DataFrame:
    """FCFS = 1 on the longest-waiting alternative of the set (FIFO's pick).

    `waiting_time` basis: rank by -waiting_time (longest wait first). On a normal
    alternative waiting_time = T - first pending message, so this is identical to
    ranking by earliest end_time; it differs only on Option-3 rows, where the
    pipeline deliberately measures from the genuine reply instead of from an
    already-answered message.
    """
    df["_fcfs_key"] = -df["waiting_time"] if basis == "waiting_time" else df["end_time"]
    g = df.groupby("choice_set")["_fcfs_key"]
    df["FCFS"] = (df["_fcfs_key"] == g.transform("min")).astype("int8")
    df["fcfs_rank"] = g.rank(method="dense").astype("int32")
    df.drop(columns="_fcfs_key", inplace=True)

    per_set = df.groupby("choice_set")["FCFS"].sum()
    ties = int((per_set > 1).sum())
    chosen = df["chosen"] == 1
    log(f"   FCFS basis: {basis}")
    log(
        f"   sets with a tied first arrival (>1 FCFS row): {ties:,} "
        f"({100 * ties / max(len(per_set), 1):.2f}%)"
    )
    log(
        f"   chosen rows that are the FCFS alternative : "
        f"{int(df.loc[chosen, 'FCFS'].sum()):,} / {int(chosen.sum()):,} "
        f"({100 * df.loc[chosen, 'FCFS'].mean():.1f}%)  <- FIFO compliance rate"
    )
    return df


# ------------------------------------------------------------------
# 3. stickiness
# ------------------------------------------------------------------
def build_reply_lag(events: pd.DataFrame) -> pd.DataFrame:
    """For every agent reply, what that same agent's PREVIOUS reply was.

    Returns a frame indexed by the reply's `event_id` with:
        prev_session  session of the agent's previous reply (NaN = first ever)
        prev_streak   how many consecutive replies the agent had just made to
                      prev_session (1 = they had only just switched to it)
        prev_time     end_time of that previous reply
    """
    ev2 = events.loc[
        events["event_type"] == 2, ["event_id", "id_session", "id_rep", "end_time"]
    ]
    ev2 = ev2.sort_values(
        ["id_rep", "end_time", "event_id"], kind="mergesort"
    ).reset_index(drop=True)

    same_agent = ev2["id_rep"] == ev2["id_rep"].shift(1)
    # Shift = a block of one agent's replies with no gap longer than SHIFT_GAP_SEC.
    gap = ev2["end_time"].diff()
    new_shift = (~same_agent) | (gap > SHIFT_GAP_SEC)
    shift_id = new_shift.cumsum()
    shift_start = ev2.groupby(shift_id)["end_time"].transform("min")

    prev_session = ev2["id_session"].shift(1).where(same_agent)
    prev_time = ev2["end_time"].shift(1).where(same_agent)

    # A "run" = consecutive replies by one agent to one session.
    new_run = ~(same_agent & (ev2["id_session"] == ev2["id_session"].shift(1)))
    run_id = new_run.cumsum()
    within_run = ev2.groupby(run_id).cumcount()  # 0-based position in the run
    run_len = ev2.groupby(run_id)["event_id"].transform("size")
    # mid-run       -> the streak so far is the position within the run
    # start of a run -> the streak is the FULL length of the previous run
    prev_streak = np.where(
        within_run > 0,
        within_run,
        run_len.shift(1).where(same_agent).fillna(0),
    )

    return pd.DataFrame(
        {
            "prev_session": prev_session.to_numpy(),
            "prev_streak": prev_streak.astype("int32"),
            "prev_time": prev_time.to_numpy(),
            "shift_id": shift_id.to_numpy(),
            "time_in_shift": (ev2["end_time"] - shift_start).to_numpy(),
        },
        index=pd.Index(ev2["event_id"].to_numpy(), name="event_id"),
    )


def add_stickiness(
    df: pd.DataFrame, events: pd.DataFrame, exploded_path: str
) -> pd.DataFrame:
    lag = build_reply_lag(events)

    # choice_set -> the event_id of the agent reply that created it. Stage 2's
    # `index` column is the pre-explode row id, i.e. exactly Stage 3's choice_set.
    expl = pd.read_csv(exploded_path, usecols=["index", "event_id"])
    expl = expl.drop_duplicates("index").set_index("index")["event_id"]

    reply_id = df["choice_set"].map(expl)
    missing = int(reply_id.isna().sum())
    if missing:
        log(f"   [WARN] {missing:,} rows whose choice_set is not in the exploded table")

    prev_session = reply_id.map(lag["prev_session"])
    df["stickiness"] = (df["id_session"] == prev_session).astype("int8")
    df["stickiness_streak"] = np.where(
        df["stickiness"] == 1, reply_id.map(lag["prev_streak"]).fillna(0), 0
    ).astype("int32")
    df["prev_reply_gap"] = (df["chosen_time"] - reply_id.map(lag["prev_time"])).astype(
        "Int64"
    )
    # Set-level shift context (constant within a stratum -> interactions / splits only).
    df["shift_id"] = reply_id.map(lag["shift_id"]).astype("Int32")
    df["time_in_shift"] = reply_id.map(lag["time_in_shift"]).astype("Int32")

    chosen = df["chosen"] == 1
    per_set = df.groupby("choice_set")["stickiness"].max()
    log(
        f"   sets where the agent's previous session is still an alternative: "
        f"{int(per_set.sum()):,} / {len(per_set):,} ({100 * per_set.mean():.1f}%)"
    )
    log(
        f"   chosen rows that are the sticky alternative: "
        f"{int(df.loc[chosen, 'stickiness'].sum()):,} / {int(chosen.sum()):,} "
        f"({100 * df.loc[chosen, 'stickiness'].mean():.1f}%)  <- raw stay rate"
    )
    gap = df.loc[chosen & (df["stickiness"] == 1), "prev_reply_gap"].dropna()
    if len(gap):
        log(
            f"   gap to the previous reply on sticky+chosen rows (sec): "
            f"median {int(gap.median()):,}, p90 {int(gap.quantile(0.9)):,}, max {int(gap.max()):,}"
        )
    log(
        f"   shifts (reply gap > {SHIFT_GAP_SEC // 60} min): {df['shift_id'].nunique():,} distinct; "
        f"time_in_shift median {df.loc[chosen, 'time_in_shift'].median() / 3600:.1f}h, "
        f"p90 {df.loc[chosen, 'time_in_shift'].quantile(0.9) / 3600:.1f}h"
    )
    return df


# ------------------------------------------------------------------
# 5. session history at T (alternative-varying, no look-ahead)
# ------------------------------------------------------------------
def add_session_history(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """How much the agent has already invested in each alternative, as of T.

    `n_prior_agent_replies` - agent replies in that session strictly before T
                              (conversation depth; the clean, no-look-ahead
                              counterpart of session_progress_left_customers).
    `time_since_agent_last_replied` - T minus the last of those replies
                              ("neglect time"; the continuous generalisation of
                              stickiness and of the Option-3 clock). NA when the
                              agent has not replied in that session yet.

    Both are computed with one global searchsorted: sessions are factorised to
    dense codes and packed into a single sortable key `code << 31 | end_time`, so
    a row's position inside its own session's block is a subtraction away.
    """
    ev2 = events.loc[events["event_type"] == 2, ["id_session", "end_time"]]
    codes, _ = pd.factorize(pd.concat([ev2["id_session"], df["id_session"]]), sort=True)
    ev_code = codes[: len(ev2)]
    row_code = codes[len(ev2) :]

    SHIFT = np.int64(1) << 31  # end_time (< 2^31) never collides with the code
    key_ev = np.sort(
        ev_code.astype("int64") * SHIFT + ev2["end_time"].to_numpy("int64")
    )
    base = row_code.astype("int64") * SHIFT  # start of this session's block

    pos = np.searchsorted(
        key_ev, base + df["chosen_time"].to_numpy("int64"), side="left"
    )
    start = np.searchsorted(key_ev, base, side="left")
    n_prior = pos - start

    last_reply = np.where(n_prior > 0, key_ev[np.maximum(pos - 1, 0)] - base, np.nan)
    since = np.where(
        n_prior > 0, df["chosen_time"].to_numpy("int64") - last_reply, np.nan
    )

    df["n_prior_agent_replies"] = n_prior.astype("int32")
    df["time_since_agent_last_replied"] = pd.array(since, dtype="Float64").astype(
        "Int64"
    )

    log(
        f"   n_prior_agent_replies: mean {n_prior.mean():.2f}, median {np.median(n_prior):.0f}, "
        f"max {n_prior.max()}; {100 * (n_prior == 0).mean():.1f}% of rows are the session's first turn"
    )
    ok = ~np.isnan(since)
    log(
        f"   time_since_agent_last_replied (sec): median {np.median(since[ok]):.0f}, "
        f"p90 {np.quantile(since[ok], 0.9):.0f}, NA {100 * (~ok).mean():.1f}%"
    )
    return df


# ------------------------------------------------------------------
# 5b. customer_response_time (the agent's own waiting time)
# ------------------------------------------------------------------
def add_customer_response_time(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """The other side of the clock: how long the AGENT waited for the customer.

    `customer_response_time` - the turn's first customer message minus the
                               agent's last reply in that session at or before
                               it, i.e. how long it took this customer to come
                               back after the agent wrote. NA when the agent has
                               not replied in that session yet.
    `is_agent_first_turn`    - 1 exactly on those NA rows (the turn is the
                               session's opening customer turn, so there is no
                               earlier reply to measure from). Filter on this
                               column rather than on the NA, and remember that
                               dropping rows breaks choice sets - use
                               `src/filter_for_models.py`, which repairs them.

    Same packed-key searchsorted as `add_session_history`, but the cut point is
    the turn's own first message (`end_time`), not the choice moment, and the
    side is "right": a reply sharing the message's whole second counts as having
    come first, which is Stage 1's canonical tie order and Stage 3's `>=` rule.
    Response time is therefore 0 on a tie, never measured back to an older reply.

    On `flag == 1` Option-3 rows the turn was reconstructed from an already
    answered turn, so the value is that turn's response time - a real number, but
    not something the agent was waiting for at T. `--flag0-only` in the filter
    script removes those sets.
    """
    ev2 = events.loc[events["event_type"] == 2, ["id_session", "end_time"]]
    codes, _ = pd.factorize(pd.concat([ev2["id_session"], df["id_session"]]), sort=True)
    ev_code = codes[: len(ev2)]
    row_code = codes[len(ev2) :]

    SHIFT = np.int64(1) << 31  # end_time (< 2^31) never collides with the code
    key_ev = np.sort(
        ev_code.astype("int64") * SHIFT + ev2["end_time"].to_numpy("int64")
    )
    base = row_code.astype("int64") * SHIFT  # start of this session's block

    turn_start = df["end_time"].to_numpy("int64")  # first message of the turn
    pos = np.searchsorted(key_ev, base + turn_start, side="right")
    start = np.searchsorted(key_ev, base, side="left")
    has_prev = pos > start

    prev_reply = np.where(has_prev, key_ev[np.maximum(pos - 1, 0)] - base, 0)
    rt = np.where(has_prev, turn_start - prev_reply, np.nan)

    df["customer_response_time"] = pd.array(rt, dtype="Float64").astype("Int64")
    df["is_agent_first_turn"] = (~has_prev).astype("int8")

    ok = has_prev
    log(
        f"   customer_response_time (sec): median {np.median(rt[ok]):.0f}, "
        f"p90 {np.quantile(rt[ok], 0.9):.0f}, max {rt[ok].max():.0f}, "
        f"zero (same-second reply) {100 * (rt[ok] == 0).mean():.2f}%"
    )
    log(
        f"   is_agent_first_turn: {int((~ok).sum()):,} rows ({100 * (~ok).mean():.1f}%) have no "
        f"earlier reply in the session -> NA"
    )
    sets_hit = df.loc[~ok, "choice_set"].nunique()
    chosen_hit = int(((~ok) & (df["chosen"] == 1)).sum())
    log(
        f"      they sit in {sets_hit:,} of {df['choice_set'].nunique():,} sets "
        f"({100 * sets_hit / df['choice_set'].nunique():.1f}%) and {chosen_hit:,} of them are the chosen row"
    )
    # Self-check: on a normal (flag == 0) row the turn is unanswered, so the last
    # reply before T is also the last reply before the turn - which makes
    # response_time + waiting_time == time_since_agent_last_replied exactly.
    if {"time_since_agent_last_replied", "waiting_time", "flag"} <= set(df.columns):
        m = ok & (df["flag"] == 0) & df["time_since_agent_last_replied"].notna()
        lhs = df.loc[m, "customer_response_time"].astype("int64") + df.loc[m, "waiting_time"]
        agree = (lhs == df.loc[m, "time_since_agent_last_replied"]).mean()
        log(
            f"   check: response_time + waiting_time == time_since_agent_last_replied on "
            f"{100 * agree:.2f}% of the {int(m.sum()):,} flag==0 rows where both exist"
        )
    return df


# ------------------------------------------------------------------
# 5c. active concurrency (set-level)
# ------------------------------------------------------------------
def add_active_concurrency(
    df: pd.DataFrame, events: pd.DataFrame, exploded_path: str, windows=ACTIVE_WINDOWS
) -> pd.DataFrame:
    """How many of the agent's concurrent sessions were *alive* just before T.

    `workload` counts every session Stage 2 considers concurrent, i.e. from
    assignment until the generous `chat_end_time` stamp - a session keeps
    counting while nothing at all happens in it. This counts only the ones with a
    pulse: a concurrent session is **active** when any message in it, customer
    message or agent reply, has `end_time` in `[T - window, T)`.

    Computed over Stage 2's **full concurrency pool** (every row of the exploded
    table for this choice set, not only the alternatives Stage 3 kept), so
    `active_concurrency_* <= workload` by construction.

    Set-level - constant within a stratum, like `workload` and `set_size`, so it
    can only enter a clogit as an interaction or a sample split.
    """
    expl = pd.read_csv(
        exploded_path, usecols=["index", "time", "concurrent_sessions"]
    )
    expl = expl[expl["index"].isin(set(df["choice_set"].unique()))].reset_index(drop=True)

    # last event of ANY type in that session, strictly before T
    codes, _ = pd.factorize(
        pd.concat([events["id_session"], expl["concurrent_sessions"]]), sort=True
    )
    ev_code = codes[: len(events)]
    alt_code = codes[len(events) :]

    SHIFT = np.int64(1) << 31
    key_ev = np.sort(
        ev_code.astype("int64") * SHIFT + events["end_time"].to_numpy("int64")
    )
    base = alt_code.astype("int64") * SHIFT
    t = expl["time"].to_numpy("int64")

    pos = np.searchsorted(key_ev, base + t, side="left")  # strictly before T
    start = np.searchsorted(key_ev, base, side="left")
    has_ev = pos > start
    last_ev = np.where(has_ev, key_ev[np.maximum(pos - 1, 0)] - base, 0)
    gap = np.where(has_ev, t - last_ev, np.iinfo("int64").max)

    cols = {}
    for w in windows:
        name = f"active_concurrency_{w // 60}min"
        expl[name] = (gap <= w).astype("int16")
        cols[name] = name
    counts = expl.groupby("index")[list(cols)].sum()

    for name in cols:
        df[name] = df["choice_set"].map(counts[name]).astype("Int32")

    head = f"active_concurrency_{windows[0] // 60}min"
    log(
        f"   pool rows read: {len(expl):,} for {expl['index'].nunique():,} choice sets; "
        f"sessions with no event before T: {int((~has_ev).sum()):,}"
    )
    for name in cols:
        c = df[name]
        log(
            f"   {name}: mean {c.mean():.2f}, median {c.median():.0f}, p90 {c.quantile(0.9):.0f}, "
            f"max {c.max()}  ({100 * c.mean() / df['workload'].mean():.0f}% of workload on average)"
        )
    log(
        f"   workload for comparison: mean {df['workload'].mean():.2f}; "
        f"rows where {head} > workload: {int((df[head] > df['workload']).sum()):,} (must be 0); "
        f"unmatched choice sets: {int(df[head].isna().sum()):,}"
    )
    return df


# ------------------------------------------------------------------
# 5d. words written so far (alternative-varying, no look-ahead)
# ------------------------------------------------------------------
def add_words_so_far(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """How many words this conversation holds **as of the choice moment**.

    `session_words_so_far_customers` - words in the session's customer messages
                                       up to and including this turn.
    `session_words_so_far_agent`     - words in the agent's replies before T.
    `session_words_so_far_all_msg`   - the two added together: the size of the
                                       conversation the agent is looking at.

    The clean counterpart of `session_words_total` (which sums the whole session,
    including what is written after T). No look-ahead, alternative-varying, so
    these can be clogit main effects.

    Cut points, deliberately asymmetric:
      * customer messages `end_time <= T` - Stage 3 counts a message sharing the
        reply's whole second as pending (its `>=` rule), so the turn the row
        describes is always fully included. The step verifies that.
      * agent replies `end_time < T` - **strictly**, so the reply the agent is
        writing at T never counts itself. Including it would put the chosen
        session's own reply length into a covariate of the chosen row.

    Counted over the whole session, not the agent's leg: a transferred session's
    new agent still reads what the customer wrote to the previous one. That is
    why these can exceed the per-leg `session_words_*` totals on the 0.2% of rows
    whose session was transferred; the step reports how many.

    `all_msg == customers + agent` by construction - never put all three in one
    model.
    """
    SHIFT = np.int64(1) << 31  # end_time (< 2^31) never collides with the code
    codes, _ = pd.factorize(
        pd.concat([events["id_session"], df["id_session"]]), sort=True
    )
    ev_code = codes[: len(events)]
    base = codes[len(events) :].astype("int64") * SHIFT
    t = df["chosen_time"].to_numpy("int64")

    end = events["end_time"].to_numpy("int64")
    words = events["number_words"].to_numpy("int64")
    etype = events["event_type"].to_numpy()

    def words_before(mask: np.ndarray, side: str) -> np.ndarray:
        """Summed `number_words` of the masked events of each row's session, up to T."""
        key = ev_code[mask].astype("int64") * SHIFT + end[mask]
        order = np.argsort(key, kind="stable")
        key = key[order]
        cum = np.concatenate([[0], np.cumsum(words[mask][order])])
        hi = np.searchsorted(key, base + t, side=side)
        lo = np.searchsorted(key, base, side="left")
        return cum[hi] - cum[lo]

    cust = words_before(etype == 1, "right")  # <= T (the pending turn is included)
    agent = words_before(etype == 2, "left")  # <  T (never the reply made at T)

    df["session_words_so_far_customers"] = cust.astype("int32")
    df["session_words_so_far_agent"] = agent.astype("int32")
    df["session_words_so_far_all_msg"] = (cust + agent).astype("int32")

    for name in (
        "session_words_so_far_customers",
        "session_words_so_far_agent",
        "session_words_so_far_all_msg",
    ):
        c = df[name]
        log(
            f"   {name}: median {c.median():.0f}, mean {c.mean():.1f}, "
            f"p90 {c.quantile(0.9):.0f}, max {c.max():,}"
        )
    turn = df["number_words_raw"] if "number_words_raw" in df else df["number_words"]
    log(
        f"   check: customers-so-far >= this turn's own words on "
        f"{100 * (cust >= turn).mean():.2f}% of rows (must be 100)"
    )
    return df


# ------------------------------------------------------------------
# 6. time of day (set-level)
# ------------------------------------------------------------------
def clock_columns(t: pd.Series) -> dict:
    """hour / day_band / is_night / dow of an epoch-seconds column (0 = Monday).
    Shared by the choice-moment clock (#6) and the first-message clock (#12)."""
    hour = (t // 3600) % 24
    day_band = pd.cut(
        hour,
        bins=[-1, 5, 11, 17, 23],
        labels=["night", "morning", "afternoon", "evening"],
    ).astype("str")
    return {
        "hour": hour.astype("int8"),
        "day_band": day_band,
        "is_night": hour.isin([22, 23, 0, 1, 2, 3, 4, 5]).astype("int8"),
        "dow": (((t // 86400) + 4) % 7).astype("int8"),
    }


def add_time_of_day(df: pd.DataFrame) -> pd.DataFrame:
    """Clock context of the choice moment. Constant within a stratum, so these
    are for interactions and sample splits only - never a clogit main effect.

    The epoch columns are the local wall clock stored as UTC (`end_date` renders
    exactly as `end_time` in UTC), so the hour is a plain modulo. Whether that
    wall clock is the contact centre's local time is a question for the data
    provider - it decides what "night" means here.
    """
    for name, col in clock_columns(df["chosen_time"]).items():
        df[name] = col

    sets = df[df["chosen"] == 1]
    log(
        f"   day_band (choice moments): "
        + ", ".join(
            f"{k} {100 * v:.0f}%"
            for k, v in sets["day_band"].value_counts(normalize=True).items()
        )
    )
    log(f"   is_night: {100 * sets['is_night'].mean():.1f}%")
    return df


# ------------------------------------------------------------------
# 4. session_progress_left_customers
# ------------------------------------------------------------------
def add_session_progress(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Customer messages left in the session after this alternative's turn.

    The row's `event_id` is the FIRST message of the pending turn (Stage 3 keeps
    the first row's values) and the turn is `n_messages` consecutive customer
    messages, so
        session_progress_left_customers = total_type1 - index_of_first - n_messages
    """
    ev1 = events.loc[events["event_type"] == 1, ["event_id", "id_session", "end_time"]]
    ev1 = ev1.sort_values(["id_session", "end_time", "event_id"], kind="mergesort")
    msg_idx = ev1.groupby("id_session").cumcount()
    msgs_total = ev1.groupby("id_session")["event_id"].transform("size")
    pos = pd.DataFrame(
        {"msg_idx": msg_idx.to_numpy(), "session_progress_total_customers": msgs_total.to_numpy()},
        index=pd.Index(ev1["event_id"].to_numpy(), name="event_id"),
    )

    idx = df["event_id"].map(pos["msg_idx"])
    total = df["event_id"].map(pos["session_progress_total_customers"])
    unmatched = int(idx.isna().sum())
    if unmatched:
        log(
            f"   [WARN] {unmatched:,} rows whose event_id is not a type-1 event in the event stream"
        )

    progress = total - idx - df["n_messages"]
    negatives = int((progress < 0).sum())
    if negatives:
        # Only possible if the same-second ordering of a turn differs from Stage 3's.
        log(
            f"   [WARN] {negatives:,} rows with a negative count (same-second ordering) - clamped to 0"
        )
        progress = progress.clip(lower=0)

    df["session_progress_total_customers"] = total.astype("Int32")
    df["session_progress_left_customers"] = progress.astype("Int32")
    df["session_progress_pct_customers"] = ((total - progress) / total).astype("float32")

    log(
        f"   session_progress_left_customers: mean {progress.mean():.2f}, median {progress.median():.0f}, "
        f"p90 {progress.quantile(0.9):.0f}, max {progress.max():.0f}"
    )
    log(
        f"   last-turn-of-session rows (session_progress_left_customers == 0): "
        f"{int((progress == 0).sum()):,} ({100 * (progress == 0).mean():.1f}%)"
    )
    return df


# ------------------------------------------------------------------
# 7. session_progress_left_all_msg - progress over ALL messages (customer + agent)
# ------------------------------------------------------------------
def add_session_msgs_left(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Messages of ANY type the session still has after this alternative's turn.

    `session_progress_left_customers` counts only the **customer** messages left;
    `session_progress_left_all_msg` counts every remaining event - customer messages *and*
    agent replies (4 more customer messages + 2 more agent replies -> 6).

    The row's `event_id` is the FIRST message of the pending turn and the turn is
    `n_messages` consecutive customer messages (an agent reply in between would
    have ended it), so in the session's full message ordering the turn occupies
    positions `idx .. idx + n_messages - 1`:

        session_progress_left_all_msg     = session_progress_total_all_msg - idx - n_messages
        session_progress_pct_all_msg = (idx + n_messages) / session_progress_total_all_msg

    i.e. the share of the whole two-sided conversation completed as of this turn
    (1.0 = this turn contains the session's last message). Ordering is Stage 1's
    canonical sort (`id_session, end_time asc, event_type desc`), so a same-second
    agent reply is placed before the visitor message exactly as Stage 3 assumes.

    NOTE: look-ahead, like `session_progress_left_customers` - descriptive / segmentation only.
    """
    ev = events[["event_id", "id_session", "end_time", "event_type"]].sort_values(
        ["id_session", "end_time", "event_type", "event_id"],
        ascending=[True, True, False, True],
        kind="mergesort",
    )
    pos = pd.DataFrame(
        {
            "all_idx": ev.groupby("id_session").cumcount().to_numpy(),
            "session_progress_total_all_msg": ev.groupby("id_session")["event_id"]
            .transform("size")
            .to_numpy(),
        },
        index=pd.Index(ev["event_id"].to_numpy(), name="event_id"),
    )

    idx = df["event_id"].map(pos["all_idx"])
    total = df["event_id"].map(pos["session_progress_total_all_msg"])
    unmatched = int(idx.isna().sum())
    if unmatched:
        log(f"   [WARN] {unmatched:,} rows whose event_id is not in the event stream")

    left = total - idx - df["n_messages"]
    negatives = int((left < 0).sum())
    if negatives:
        # Only possible if the same-second ordering of a turn differs from Stage 3's.
        log(
            f"   [WARN] {negatives:,} rows with a negative count (same-second ordering)"
            f" - clamped to 0"
        )
        left = left.clip(lower=0)

    df["session_progress_total_all_msg"] = total.astype("Int32")
    df["session_progress_left_all_msg"] = left.astype("Int32")
    df["session_progress_pct_all_msg"] = ((total - left) / total).astype("float32")

    log(
        f"   session_progress_total_all_msg : mean {total.mean():.2f}, median {total.median():.0f}, "
        f"max {total.max():.0f}"
    )
    log(
        f"   session_progress_left_all_msg: mean {left.mean():.2f}, median {left.median():.0f}, "
        f"p90 {left.quantile(0.9):.0f}, max {left.max():.0f}"
    )
    log(
        f"   session_progress_pct_all_msg: mean {df['session_progress_pct_all_msg'].mean():.3f}, "
        f"median {df['session_progress_pct_all_msg'].median():.3f}; "
        f"turns that close the session (== 1.0): "
        f"{int((left == 0).sum()):,} ({100 * (left == 0).mean():.1f}%)"
    )
    return df


# ------------------------------------------------------------------
# 8. number_words truncation (turn-wise)
# ------------------------------------------------------------------
def truncate_number_words(df: pd.DataFrame, cap: int = WORDS_CAP) -> pd.DataFrame:
    """Cap the TURN's word count: a row with more than `cap` words counts as `cap`.

    `number_words` on a choice-set row is Stage 3's SUM over the whole pending turn,
    and the cap applies to that turn total (not to each message separately), so
    every row ends up at most `cap`. The untouched value is kept as
    `number_words_raw`.
    """
    df["number_words_raw"] = df["number_words"]
    df["number_words"] = df["number_words"].clip(upper=cap)

    n_hit = int((df["number_words_raw"] > cap).sum())
    log(f"   cap: turn total at {cap} words")
    log(
        f"   rows truncated: {n_hit:,} ({100 * n_hit / max(len(df), 1):.3f}%), "
        f"max {int(df['number_words_raw'].max()):,} -> {int(df['number_words'].max()):,}, "
        f"mean {df['number_words_raw'].mean():.2f} -> {df['number_words'].mean():.2f}"
    )
    return df


# ------------------------------------------------------------------
# 9. sentiment truncation (turn-wise)
# ------------------------------------------------------------------
def truncate_sentiment(df: pd.DataFrame, cap: int = SENTIMENT_CAP) -> pd.DataFrame:
    """Clip the TURN's summed sentiment to [-cap, +cap]; keep the raw value.

    `sentiment` on a choice-set row is Stage 3's SUM over the whole pending turn,
    and the cap applies to that turn total (not to each message separately): a
    turn summing to -11 becomes -cap, it is NOT capped per message and re-summed.
    Winsorizing, not trimming - no row is dropped, only the value is pulled to
    the bound.

    `cap` is hardcoded (default +-3) instead of re-estimated from each run's P1 /
    P99, so the covariate means the same thing across runs. +-3 happens to be
    exactly the 1st / 99th percentile of the current table, and the empirical
    percentiles are logged so a drift is visible.

    `sentiment_type_turn` is the SIGN of this column and clipping never crosses
    zero, so that column is identical whether it is built before or after this
    step.
    """
    df["sentiment_raw"] = df["sentiment"]
    df["sentiment"] = df["sentiment"].clip(lower=-cap, upper=cap)

    raw = df["sentiment_raw"]
    n_lo = int((raw < -cap).sum())
    n_hi = int((raw > cap).sum())
    n_hit = n_lo + n_hi
    p01, p99 = raw.quantile(0.01), raw.quantile(0.99)
    log(f"   cap: turn-summed sentiment clipped to [{-cap}, {cap}]")
    log(
        f"   rows truncated: {n_hit:,} ({100 * n_hit / max(len(df), 1):.3f}%) - "
        f"{n_lo:,} below {-cap}, {n_hi:,} above {cap}"
    )
    log(
        f"   range {int(raw.min())} .. {int(raw.max())} -> "
        f"{int(df['sentiment'].min())} .. {int(df['sentiment'].max())}; "
        f"mean {raw.mean():.4f} -> {df['sentiment'].mean():.4f}, "
        f"sd {raw.std():.4f} -> {df['sentiment'].std():.4f}"
    )
    log(
        f"   empirical P1 / P99 of the raw column: {p01:.1f} / {p99:.1f} "
        f"(expected {-cap} / {cap} - the cap is hardcoded, so a mismatch here is "
        f"information, not an error)"
    )
    return df


# ------------------------------------------------------------------
# 10. sentiment_type over the whole turn
# ------------------------------------------------------------------
def add_sentiment_type_turn(df: pd.DataFrame) -> pd.DataFrame:
    """sentiment_type recomputed for the whole pending turn.

    Stage 3 SUMs `sentiment` over the turn but keeps the FIRST message's
    `sentiment_type`, so on multi-message turns the two disagree. Per message,
    `sentiment_type` is exactly the sign of `sentiment` (1 = positive, 2 = negative,
    3 = neutral; Dictionary 6), so the turn-level type is the sign of the summed
    `sentiment`, in the same codes. The original column is left untouched.
    """
    s = df["sentiment"]
    df["sentiment_type_turn"] = np.select([s > 0, s < 0], [1, 2], default=3).astype("int8")

    multi = df["n_messages"] > 1
    differs = df["sentiment_type_turn"] != df["sentiment_type"]
    counts = df["sentiment_type_turn"].value_counts()
    log(
        f"   positive {counts.get(1, 0):,}, negative {counts.get(2, 0):,}, "
        f"neutral {counts.get(3, 0):,}"
    )
    log(
        f"   rows where it differs from the first-message sentiment_type: "
        f"{int(differs.sum()):,} ({100 * differs.mean():.1f}%), "
        f"all multi-message: {bool((~differs | multi).all())}"
    )
    return df


# ------------------------------------------------------------------
# 11. sentiment sign dummies
# ------------------------------------------------------------------
def add_sentiment_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """0/1 dummies for the sign of the turn's summed `sentiment`.

    `sentiment_positive` = 1 where sentiment > 0, `sentiment_negative` = 1 where
    sentiment < 0, `sentiment_neutral` = 1 where sentiment == 0; each is 0 on the
    other two groups. Mutually exclusive and exhaustive, so exactly one is 1 per
    row and they sum to 1 - hence **only two may enter a clogit**, the third being
    the reference category (all three together are perfectly collinear).

    Same information as `sentiment_type_turn` (1/2/3), in dummy form. Built from
    the capped `sentiment`; the cap never crosses zero, so `sentiment_raw` gives
    the identical split. No existing column is touched.
    """
    s = df["sentiment"]
    df["sentiment_positive"] = (s > 0).astype("int8")
    df["sentiment_negative"] = (s < 0).astype("int8")
    df["sentiment_neutral"] = (s == 0).astype("int8")

    n = max(len(df), 1)
    pos, neg, neu = (
        int(df["sentiment_positive"].sum()),
        int(df["sentiment_negative"].sum()),
        int(df["sentiment_neutral"].sum()),
    )
    log(
        f"   sentiment_positive {pos:,} ({100 * pos / n:.1f}%), "
        f"sentiment_negative {neg:,} ({100 * neg / n:.1f}%), "
        f"sentiment_neutral {neu:,} ({100 * neu / n:.1f}%)"
    )
    total = df["sentiment_positive"] + df["sentiment_negative"] + df["sentiment_neutral"]
    log(f"   exactly one dummy per row: {bool((total == 1).all())}")
    # same split as sentiment_type_turn (1 pos / 2 neg / 3 neutral) and sign-stable
    # under the +-3 cap
    agrees = (
        (df["sentiment_positive"] == (df["sentiment_type_turn"] == 1))
        & (df["sentiment_negative"] == (df["sentiment_type_turn"] == 2))
        & (df["sentiment_neutral"] == (df["sentiment_type_turn"] == 3))
    ).all()
    raw_same = (np.sign(df["sentiment_raw"]) == np.sign(df["sentiment"])).all()
    log(
        f"   matches sentiment_type_turn: {bool(agrees)}; "
        f"same split on the uncapped sentiment_raw: {bool(raw_same)}"
    )
    log("   [INFO] collinear by construction - enter only two, e.g. drop sentiment_neutral")
    return df


# ------------------------------------------------------------------
# 12. the session's first customer message (alternative-varying)
# ------------------------------------------------------------------
def add_first_message(
    df: pd.DataFrame,
    events: pd.DataFrame,
    words_cap: int = WORDS_CAP,
    sentiment_cap: int = SENTIMENT_CAP,
) -> pd.DataFrame:
    """Covariates of each alternative's session, taken at its FIRST customer message.

    Constant within a session but different across the sessions of a choice set,
    so - unlike the choice-moment clock (#6) - they can be clogit main effects.
    No look-ahead: every alternative has a pending (or, for Option 3, an earlier)
    customer turn before T, so the session's first customer message precedes T.

    The first message is the session's first type-1 in the Stage 1 event stream,
    ordered (`end_time`, `event_id`) exactly as in `session_progress_*_customers`.
    Its `end_time` is the agent-visible moment: Stage 1's type-7 fix moved it to
    the queue exit (median gap to `queue_exit_time` = 0 s), so the clock columns
    and `session_age` are on the same clock as `waiting_time` and Stage 2's
    concurrency lower bound.

    `first_msg_number_words` / `first_msg_sentiment` get the same caps as the turn
    columns (raw kept as `*_raw`), and `first_msg_sentiment_*` the same sign
    dummies - enter two of the three. `session_arrival_rank` is FCFS by session
    arrival (1 = the session that reached the agent first), whereas `fcfs_rank`
    ranks the pending turns.
    """
    ev1 = events.loc[
        events["event_type"] == 1,
        [
            "id_session",
            "end_time",
            "event_id",
            "number_words",
            "number_chars",
            "number_lines",
            "duration",
            "sentiment",
            "sentiment_type",
        ],
    ]
    first = (
        ev1.sort_values(["id_session", "end_time", "event_id"], kind="mergesort")
        .drop_duplicates("id_session")
        .set_index("id_session")
    )

    sess = df["id_session"]
    unmatched = int((~sess.isin(first.index)).sum())
    if unmatched:
        log(f"   [WARN] {unmatched:,} rows whose session has no customer message in the events")

    t_first = sess.map(first["end_time"])
    df["first_msg_event_id"] = sess.map(first["event_id"]).astype("Int64")
    df["first_msg_time"] = t_first.astype("Int64")

    words = sess.map(first["number_words"])
    df["first_msg_number_words_raw"] = words.astype("Int32")
    df["first_msg_number_words"] = words.clip(upper=words_cap).astype("Int32")
    for c in ("number_chars", "number_lines", "duration"):
        df[f"first_msg_{c}"] = sess.map(first[c]).astype("Int32")

    sent = sess.map(first["sentiment"])
    df["first_msg_sentiment_raw"] = sent.astype("Int32")
    df["first_msg_sentiment"] = sent.clip(lower=-sentiment_cap, upper=sentiment_cap).astype("Int32")
    df["first_msg_sentiment_type"] = sess.map(first["sentiment_type"]).astype("Int8")
    df["first_msg_sentiment_positive"] = (sent > 0).astype("int8")
    df["first_msg_sentiment_negative"] = (sent < 0).astype("int8")
    df["first_msg_sentiment_neutral"] = (sent == 0).astype("int8")

    for name, col in clock_columns(t_first).items():
        df[f"first_msg_{name}"] = col

    df["session_age"] = (df["chosen_time"] - t_first).astype("Int64")
    df["session_arrival_rank"] = (
        df.groupby("choice_set")["first_msg_time"].rank(method="dense").astype("Int32")
    )

    # --- checks ---------------------------------------------------------------
    sessions = df.drop_duplicates("id_session")
    log(f"   {len(sessions):,} distinct sessions across {len(df):,} rows")
    log(
        f"   first_msg_number_words: median {sessions['first_msg_number_words_raw'].median():.0f}, "
        f"max {int(sessions['first_msg_number_words_raw'].max())} -> capped at {words_cap} on "
        f"{int((df['first_msg_number_words_raw'] > words_cap).sum()):,} rows"
    )
    log(
        f"   first_msg_duration == 0 on {100 * (sessions['first_msg_duration'] == 0).mean():.1f}% "
        f"of sessions (typing time is often not recorded)"
    )
    n_cap = int(((sent < -sentiment_cap) | (sent > sentiment_cap)).sum())
    log(
        f"   first_msg_sentiment: P1 / P99 {sent.quantile(0.01):.0f} / {sent.quantile(0.99):.0f}, "
        f"{n_cap:,} rows clipped to +-{sentiment_cap}; "
        f"positive {100 * (sent > 0).mean():.1f}%, negative {100 * (sent < 0).mean():.1f}%, "
        f"neutral {100 * (sent == 0).mean():.1f}%"
    )
    sign_code = pd.Series(np.select([sent > 0, sent < 0], [1, 2], default=3), index=df.index)
    log(
        f"   first_msg_sentiment_type == sign of first_msg_sentiment: "
        f"{bool((sign_code == df['first_msg_sentiment_type']).all())}"
    )
    # The row's turn starts at or after the session's first message, and its
    # waiting clock starts no earlier than that turn (later on Option-3 rows).
    log(
        f"   first message at or before the row's turn: "
        f"{bool((t_first <= df['end_time']).all())}; "
        f"session_age >= waiting_time: {bool((df['session_age'] >= df['waiting_time']).all())}"
    )
    log(
        f"   rows whose turn IS the session's first message: "
        f"{100 * (df['first_msg_event_id'] == df['event_id']).mean():.1f}%"
    )
    log(
        f"   session_age (sec): median {df['session_age'].median():,.0f}, "
        f"p90 {df['session_age'].quantile(0.9):,.0f}"
    )
    chosen = df["chosen"] == 1
    first_in = (df["session_arrival_rank"] == 1).astype("int8")
    chance = (1 / df.loc[chosen, "set_size"]).mean()
    log(
        f"   chosen rows that are the earliest-arrived session (rank 1): "
        f"{100 * first_in[chosen].mean():.1f}% (chance ~{100 * chance:.1f}%); "
        f"rank-1 rows that are also FCFS: {100 * df.loc[first_in == 1, 'FCFS'].mean():.1f}%"
    )
    return df


# ------------------------------------------------------------------
# 13. session metadata known at assignment (alternative-varying)
# ------------------------------------------------------------------
def add_session_metadata(
    df: pd.DataFrame, sessions_path: str, exploded_path: str
) -> pd.DataFrame:
    """Session-level fields from `merged_session.csv` that are fixed when the
    session is handed to the agent (no look-ahead), plus the agent's workload at
    that moment.

    Transferred sessions have one metadata row per agent (subsession), so a row is
    joined on (`id_session`, the agent who made this choice) - that agent comes
    from Stage 2's exploded table, the same id Stage 2 used for concurrency - and
    falls back to the session's first subsession if the pair is not found.

        session_queue_time       pre-assignment queue wait (sec)
        session_first_conv       provider code: 1 = the visitor's first conversation
                                 (verified: 99.8% of code-1 sessions have no earlier
                                 session of the same id_visitor), 2 = returning
        session_is_first_conv    the same as 0/1
        session_origin           provider code 1/2/3 (undocumented - ask the provider)
        session_engagement_skill provider code (98.8% are 1)
        session_id_initiator     raw: 1 or an agent id
        session_initiator_type   0 = initiator id 1 (system / customer?),
                                 1 = this agent, 2 = another agent  (meaning to be
                                 confirmed with the provider)
        session_workload_at_assignment
                                 other sessions this agent had open when this one
                                 was assigned: Stage 2's mask
                                 `queue_exit_time' < t <= chat_end_time'` evaluated
                                 at t = this session's `queue_exit_time`
        session_words_total      words in the whole session leg (visitor + agent)
        session_words_visitor    words the customer wrote in it
        session_words_agent      words the agent wrote in it

    The three word totals are the exception to the no-look-ahead rule below: they
    sum the whole session, including messages written after T, so they are
    descriptive / segmentation variables, not clean controls (same status as
    `session_progress_total_*`). Requested after the 2026-11-02 meeting.
    They are per **agent leg**, like every other column here: for the 479
    transferred sessions each agent's metadata row carries only its own leg
    (verified: 477 of the 479 carry different totals), and `total_number_words`
    is exactly `visitor_number_words + agent_number_words` (100% of rows;
    `other_number_words` is counted elsewhere and is not included). Verified
    against our own event stream: the provider's visitor / agent totals equal the
    summed `number_words` of the session leg's type-1 / type-2 events on 100% of
    316,614 legs.

    Known-abandonment sessions (`outcome == 4`) are dropped first, as in Stage 2.
    Deliberately NOT carried: anything summarising the whole session or its end
    (outcome, transfer_agent, NPS/CSAT, chat_sentiment, score, *_sent, the other
    total_* / duration totals, inner_wait, other_time, is_interactive) - all
    look-ahead. `first_sent` is skipped too: it equals the first message's
    sentiment on only 54% of sessions.
    """
    meta_cols = [
        "id_session",
        "id_rep",
        "subsession",
        "outcome",
        "queue_exit_time",
        "chat_end_time",
        "queue_time",
        "first_conv",
        "origin",
        "engagement_skill",
        "id_initiator",
        "visitor_number_words",
        "agent_number_words",
        "total_number_words",
    ]
    s = pd.read_csv(
        sessions_path, skipinitialspace=True, usecols=lambda c: c.strip() in meta_cols
    )
    s.columns = s.columns.str.strip()
    s = s[s["outcome"] != 4]
    s = s.sort_values(["id_session", "subsession"], kind="mergesort").reset_index(drop=True)

    # --- workload at assignment, per agent, with packed (agent, time) keys ------
    SHIFT = np.int64(1) << 31  # epoch seconds (< 2^31) never collide with the code
    base = pd.factorize(s["id_rep"])[0].astype("int64") * SHIFT
    qe = s["queue_exit_time"].to_numpy("int64")
    ce = s["chat_end_time"].to_numpy("int64")
    bad_window = int((ce < qe).sum())
    # A window with ce < qe never satisfies qe' < t <= ce', and neither does
    # [qe, qe], so clipping keeps the count exact while making "closed before t"
    # imply "assigned before t".
    ce = np.maximum(ce, qe)
    key_qe = np.sort(base + qe)
    key_ce = np.sort(base + ce)
    start_qe = np.searchsorted(key_qe, base, side="left")
    start_ce = np.searchsorted(key_ce, base, side="left")
    assigned_before = np.searchsorted(key_qe, base + qe, side="left") - start_qe
    closed_before = np.searchsorted(key_ce, base + qe, side="left") - start_ce
    s["workload_at_assignment"] = assigned_before - closed_before

    ini = s["id_initiator"]
    s["initiator_type"] = np.select([ini == 1, ini == s["id_rep"]], [0, 1], default=2)
    s["is_first_conv"] = (s["first_conv"] == 1).astype("int8")

    # --- join on (session, this choice set's agent) ---------------------------
    expl = pd.read_csv(exploded_path, usecols=["index", "id_rep"])
    expl = expl.drop_duplicates("index").set_index("index")["id_rep"]
    set_rep = df["choice_set"].map(expl).fillna(-1).astype("int64").to_numpy()

    first_pair = ~s.duplicated(["id_session", "id_rep"])
    first_sess = ~s.duplicated("id_session")
    rows_pair = np.flatnonzero(first_pair.to_numpy())
    rows_sess = np.flatnonzero(first_sess.to_numpy())
    p = pd.MultiIndex.from_frame(s.loc[first_pair, ["id_session", "id_rep"]]).get_indexer(
        pd.MultiIndex.from_arrays([df["id_session"].to_numpy(), set_rep])
    )
    pos = np.where(p >= 0, rows_pair[p], -1)
    fallback = pos < 0
    q = pd.Index(s.loc[first_sess, "id_session"]).get_indexer(
        df["id_session"].to_numpy()[fallback]
    )
    pos[fallback] = np.where(q >= 0, rows_sess[q], -1)
    found = pos >= 0

    def take(col: str, dtype: str) -> pd.Series:
        vals = pd.Series(s[col].to_numpy()[np.maximum(pos, 0)], index=df.index)
        return vals.where(found).astype(dtype)

    df["session_queue_time"] = take("queue_time", "Int32")
    df["session_first_conv"] = take("first_conv", "Int8")
    df["session_is_first_conv"] = take("is_first_conv", "Int8")
    df["session_origin"] = take("origin", "Int8")
    df["session_engagement_skill"] = take("engagement_skill", "Int8")
    df["session_id_initiator"] = take("id_initiator", "Int64")
    df["session_initiator_type"] = take("initiator_type", "Int8")
    df["session_workload_at_assignment"] = take("workload_at_assignment", "Int32")
    # Look-ahead (whole session, both sides) - descriptive use only.
    df["session_words_total"] = take("total_number_words", "Int32")
    df["session_words_visitor"] = take("visitor_number_words", "Int32")
    df["session_words_agent"] = take("agent_number_words", "Int32")

    # --- checks ---------------------------------------------------------------
    n_fb = int((fallback & found).sum())
    log(
        f"   matched on (session, agent): {int((~fallback).sum()):,}; "
        f"fallback to the first subsession: {n_fb:,}; unmatched: {int((~found).sum()):,}"
    )
    if bad_window:
        log(f"   [INFO] {bad_window:,} metadata rows with chat_end < queue_exit (never open)")
    sessions = df[found].drop_duplicates("id_session")
    log(
        f"   session_queue_time (sec): median {sessions['session_queue_time'].median():.0f}, "
        f"p90 {sessions['session_queue_time'].quantile(0.9):.0f}"
    )
    log(
        f"   session_is_first_conv: {100 * sessions['session_is_first_conv'].mean():.1f}% of sessions; "
        f"session_origin: "
        + ", ".join(
            f"{k} {100 * v:.1f}%"
            for k, v in sessions["session_origin"].value_counts(normalize=True).items()
        )
    )
    log(
        f"   session_initiator_type (0 id 1 / 1 this agent / 2 other agent): "
        + ", ".join(
            f"{k} {100 * v:.1f}%"
            for k, v in sessions["session_initiator_type"]
            .value_counts(normalize=True)
            .sort_index()
            .items()
        )
    )
    w = df["session_workload_at_assignment"]
    log(
        f"   session_workload_at_assignment: mean {w.mean():.2f}, median {w.median():.0f}, "
        f"p90 {w.quantile(0.9):.0f}  (vs workload at T: mean {df['workload'].mean():.2f})"
    )
    split_ok = (
        sessions["session_words_total"]
        == sessions["session_words_visitor"] + sessions["session_words_agent"]
    ).mean()
    log(
        f"   session_words_total (per agent leg, LOOK-AHEAD): median "
        f"{sessions['session_words_total'].median():.0f}, "
        f"p90 {sessions['session_words_total'].quantile(0.9):.0f}, "
        f"max {sessions['session_words_total'].max():.0f}; visitor median "
        f"{sessions['session_words_visitor'].median():.0f}, agent median "
        f"{sessions['session_words_agent'].median():.0f}"
    )
    log(f"      check: total == visitor + agent on {100 * split_ok:.2f}% of sessions")
    if "session_words_so_far_customers" in df.columns:
        over = int((df["session_words_so_far_customers"] > df["session_words_visitor"]).sum())
        log(
            f"      rows where words-so-far exceeds this leg's visitor total: {over:,} "
            f"(transferred sessions only - so-far counts the whole session, these totals the leg)"
        )
    return df


def remove_waiting_time_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove waiting_time outliers using a global 99th-percentile threshold.

    Rules:
    1. Calculate the 99th percentile of waiting_time across ALL rows.
    2. A row is an outlier if waiting_time >= the 99th percentile.
    3. If an outlier row was chosen (chosen == 1), remove the entire choice_set.
    4. If an outlier belongs to a choice_set with exactly 2 rows,
       remove the entire choice_set.
    5. Otherwise, remove only the outlier row and keep the other
       rows in the choice_set.
    """

    df = df.copy()

    # Calculate one global P99 across all rows
    p99 = df["waiting_time"].quantile(0.99)

    # Identify outlier rows
    outlier = df["waiting_time"] >= p99

    # Choice sets that must be removed entirely
    remove_choice_sets = set()

    # 1. If an outlier was chosen, remove its entire choice_set
    chosen_outliers = df.loc[outlier & (df["chosen"] == 1), "choice_set"]
    remove_choice_sets.update(chosen_outliers)

    # 2. If an outlier belongs to a choice_set with exactly 2 rows,
    #    remove the entire choice_set
    choice_set_sizes = df.groupby("choice_set").size()

    two_row_outliers = df.loc[
        outlier & df["choice_set"].isin(choice_set_sizes[choice_set_sizes == 2].index),
        "choice_set",
    ]
    remove_choice_sets.update(two_row_outliers)

    # 3. Remove entire choice sets identified above
    remove_entire_set = df["choice_set"].isin(remove_choice_sets)

    # 4. For remaining choice sets, remove only the outlier rows
    remove_single_outlier = outlier & ~remove_entire_set

    # Final filter
    df_clean = df.loc[~(remove_entire_set | remove_single_outlier)].copy()

    # Logging / diagnostics
    n_original = len(df)
    n_removed = n_original - len(df_clean)
    n_sets_original = df["choice_set"].nunique()
    n_sets_removed = len(remove_choice_sets)
    n_sets_remaining = df_clean["choice_set"].nunique()

    log(f"   Waiting-time P99: {p99:.4f}")
    log(f"   Outlier rows (waiting_time >= P99): {int(outlier.sum()):,}")
    log(f"   Choice sets removed entirely: {n_sets_removed:,}")
    log(
        f"   Rows removed entirely with their choice set: "
        f"{int(remove_entire_set.sum()):,}"
    )
    log(f"   Individual outlier rows removed: " f"{int(remove_single_outlier.sum()):,}")
    log(
        f"   Total rows removed: {n_removed:,} / {n_original:,} "
        f"({100 * n_removed / max(n_original, 1):.2f}%)"
    )
    log(f"   Choice sets: {n_sets_original:,} -> {n_sets_remaining:,}")

    return df_clean


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Stage 4 - prepare the choice-set table for the conditional logit"
    )
    ap.add_argument(
        "--choicesets",
        default=None,
        help="Stage 3 table (default: newest df_choicesets_*.csv)",
    )
    ap.add_argument("--events", default=DEFAULT_EVENTS, help="Stage 1 event stream")
    ap.add_argument(
        "--exploded", default=DEFAULT_EXPLODED, help="Stage 2 exploded table"
    )
    ap.add_argument(
        "--sessions", default=DEFAULT_SESSIONS, help="session metadata (merged_session.csv)"
    )
    ap.add_argument(
        "--out", default=None, help="output CSV (default: df_reg_ready_<today>.csv)"
    )
    ap.add_argument(
        "--fcfs-basis", choices=["waiting_time", "end_time"], default="waiting_time"
    )
    ap.add_argument(
        "--drop-no-chosen",
        action="store_true",
        help="also drop strata with no chosen row (they carry no information either)",
    )
    ap.add_argument(
        "--words-cap",
        type=int,
        default=WORDS_CAP,
        help=f"cap a turn's number_words at this value (default {WORDS_CAP})",
    )
    ap.add_argument(
        "--sentiment-cap",
        type=int,
        default=SENTIMENT_CAP,
        help=f"clip a turn's summed sentiment to [-N, +N] (default {SENTIMENT_CAP})",
    )
    ap.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="debug: read only the first N choice-set rows",
    )
    args = ap.parse_args()

    t0 = time.time()
    cs_path = args.choicesets or newest_choicesets()
    out_path = args.out or f"df_reg_ready_{datetime.today().strftime('%d_%m_%Y')}.csv"
    for p in (cs_path, args.events, args.exploded, args.sessions):
        if not os.path.exists(p):
            sys.exit(f"Missing input: {p}")

    log("\n==============================")
    log("STAGE 4 - ANALYSIS PREP")
    log("==============================")
    log(f"choice sets : {cs_path}")
    log(f"events      : {args.events}")
    log(f"exploded    : {args.exploded}")
    log(f"sessions    : {args.sessions}")
    log(f"output      : {out_path}\n")

    log("[1/18] loading the choice-set table...")
    df = pd.read_csv(cs_path, nrows=args.nrows)
    df.columns = df.columns.str.strip()
    log(f"   {len(df):,} rows x {df.shape[1]} cols  ({time.time() - t0:.0f}s)")

    log("\n[2/18] dropping single-alternative choice sets...")
    df = filter_multi_alternative(df)

    # Outliers go BEFORE anything set-dependent (set_size, FCFS): a partial removal
    # can take out a set's FCFS row or shrink it to one alternative. P99 is still
    # taken over the size-filtered table, as before.
    log("\n[3/18] remove waiting time outliers...")
    df = remove_waiting_time_outliers(df)
    log("   re-applying the size filter (partial removals can leave a singleton)...")
    df = filter_multi_alternative(df)

    no_chosen =df.groupby("choice_set")["chosen"].sum()
    n_no_chosen = int((no_chosen == 0).sum())
    if args.drop_no_chosen and n_no_chosen:
        bad = no_chosen.index[no_chosen == 0]
        df = df[~df["choice_set"].isin(bad)].copy()
        log(f"   dropped {n_no_chosen:,} no-chosen strata ({len(df):,} rows remain)")
    elif n_no_chosen:
        log(
            f"   [INFO] {n_no_chosen:,} strata still have no chosen row - clogit drops them "
            f"anyway; use --drop-no-chosen to remove them here"
        )

    log("\n[4/18] FCFS (first come, first served)...")
    df = add_fcfs(df, args.fcfs_basis)

    log("\n[5/18] loading the event stream + stickiness...")
    events = pd.read_csv(
        args.events,
        usecols=[
            "event_id",
            "id_session",
            "id_rep",
            "event_type",
            "end_time",
            "number_words",
            "number_chars",
            "number_lines",
            "duration",
            "sentiment",
            "sentiment_type",
        ],
    )
    log(f"   {len(events):,} events")
    df = add_stickiness(df, events, args.exploded)

    log("\n[6/18] session_progress_left_customers (customer messages left)...")
    df = add_session_progress(df, events)

    log("\n[7/18] session_progress_left_all_msg (all messages left: customer + agent)...")
    df = add_session_msgs_left(df, events)

    log(
        "\n[8/18] session history at T (n_prior_agent_replies, time_since_agent_last_replied)..."
    )
    df = add_session_history(df, events)

    log("\n[9/18] customer_response_time (the agent's own waiting time)...")
    df = add_customer_response_time(df, events)

    log(f"\n[10/18] active concurrency ({', '.join(str(w // 60) + 'min' for w in ACTIVE_WINDOWS)})...")
    df = add_active_concurrency(df, events, args.exploded, ACTIVE_WINDOWS)

    log("\n[11/18] words written so far (session_words_so_far_*)...")
    df = add_words_so_far(df, events)

    log("\n[12/18] time of day...")
    df = add_time_of_day(df)

    log(f"\n[13/18] truncating number_words at {args.words_cap}...")
    df = truncate_number_words(df, args.words_cap)

    log(f"\n[14/18] truncating sentiment at +-{args.sentiment_cap}...")
    df = truncate_sentiment(df, args.sentiment_cap)

    log("\n[15/18] sentiment_type over the whole turn...")
    df = add_sentiment_type_turn(df)

    log("\n[16/18] sentiment sign dummies...")
    df = add_sentiment_dummies(df)

    log("\n[17/18] the session's first customer message...")
    df = add_first_message(df, events, args.words_cap, args.sentiment_cap)

    log("\n[18/18] session metadata known at assignment...")
    df = add_session_metadata(df, args.sessions, args.exploded)

    log(f"\nwriting {out_path} ...")
    df.to_csv(out_path, index=False)
    log(
        f"   {len(df):,} rows x {df.shape[1]} cols, {df['choice_set'].nunique():,} choice sets"
    )
    log(f"\nStage 4 done in {(time.time() - t0) / 60:.1f} min")
    log("\nNew columns")
    log("  alternative-varying (usable as clogit main effects):")
    log("      FCFS, fcfs_rank, stickiness, stickiness_streak, n_prior_agent_replies,")
    log("      time_since_agent_last_replied, customer_response_time (NA where is_agent_first_turn == 1),")
    log("      session_words_so_far_customers, session_words_so_far_agent,")
    log("      session_words_so_far_all_msg (= the first two added - never enter all three),")
    log("      session_progress_left_customers, session_progress_total_customers,")
    log("      session_progress_pct_customers, session_progress_left_all_msg, session_progress_total_all_msg,")
    log("      session_progress_pct_all_msg, sentiment_type_turn,")
    log("      sentiment_positive, sentiment_negative, sentiment_neutral")
    log("      (the 3 dummies are collinear - enter only two, the third is the reference)")
    log("    per session (first message / metadata - constant per session, varies in a set):")
    log("      first_msg_number_words, first_msg_number_chars, first_msg_number_lines,")
    log("      first_msg_duration, first_msg_sentiment, first_msg_sentiment_type,")
    log("      first_msg_sentiment_positive/negative/neutral (enter two), first_msg_hour,")
    log("      first_msg_day_band, first_msg_is_night, first_msg_dow, session_age,")
    log("      session_arrival_rank, session_queue_time, session_is_first_conv,")
    log("      session_origin, session_engagement_skill, session_initiator_type,")
    log("      session_workload_at_assignment")
    log("    look-ahead (whole session - descriptive / segmentation only):")
    log("      session_words_total, session_words_visitor, session_words_agent,")
    log("      session_progress_total_*, session_progress_left_*, session_progress_pct_*")
    log("  truncated: number_words (original kept as number_words_raw)")
    log("             sentiment    (original kept as sentiment_raw)")
    log("             first_msg_number_words / first_msg_sentiment (originals kept as *_raw)")
    log(
        "  set-level - CONSTANT within a stratum, so interactions / sample splits only:"
    )
    log(
        "      set_size, prev_reply_gap, shift_id, time_in_shift, hour, day_band, is_night, dow,"
    )
    log(
        "      "
        + ", ".join(f"active_concurrency_{w // 60}min" for w in ACTIVE_WINDOWS)
    )
    log("  markers: is_agent_first_turn (1 = no earlier agent reply in the session,")
    log("           so customer_response_time is NA - filter with src/filter_for_models.py)")


if __name__ == "__main__":
    main()
