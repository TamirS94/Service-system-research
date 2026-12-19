# ==============================
# Stage 5 - Performance tables: prioritization counts, throughput and 1/LOS
# ==============================
"""
Builds the tables for the "is the system better managed?" hypotheses: how an
agent prioritizes (the four prioritization counts and their ratios) next to how
the system performs (throughput, 1/LOS, customer wait). These are whole-
conversation / whole-agent quantities computed from the choices themselves, so
they are NOT covariates for the conditional logit (look-ahead and circular) and
are written to their own tables, not joined onto Stage 4's output.

Outputs (repo root)
-------------------
    df_session_prio_<date>.csv   one row per session (conversation)
    df_agent_perf_<date>.csv     one row per agent

The four prioritization counts (note of 8 May 2026, p. 3)
---------------------------------------------------------
Counted per (session, agent) and summed to the session and to the agent.

    (1) n_chosen_competing   chosen in a choice set with more than one waiting
                             conversation (Stage 3 chosen row, set size > 1)
    (2) n_chosen_alone       chosen while it was the only waiting conversation:
                             a Stage 3 chosen row in a one-alternative set, plus
                             agent replies Stage 2 never turned into a choice
                             moment (the agent had at most one session open) that
                             answered a waiting customer turn - same rule as
                             Stage 3, including Option 3 for flag=1 re-engagements
    (3) n_ignored            not chosen while it had an unanswered customer turn
                             (a Stage 3 chosen=0 row), outside the last lag
    (4) n_ignored_last_lag   the same, inside the last lag

"Ignored" is counted ONLY while the customer was waiting, i.e. from the Stage 3
table (rows exist only for sessions with a pending customer turn). The Stage 2
concurrency lists also hold sessions with nothing pending - mostly the ~20 min
between a session's last event and its chat_end stamp - and are not used.

**Last lag** = the customer's final turn that is never answered: the customer
wrote after the agent's last reply and no agent replied to the session again
before it closed. A chosen=0 row is in the last lag when the session has no
agent reply at or after the choice moment T.

Ratios: r_<count> = count / n_choice_events (the sum of the four), so the four
shares sum to 1 - enter at most three in a regression. Also the note's headline
ratios chosen_vs_ignored = (1) / ((1)+(3)) and chosen_vs_ignored_incl_alone =
((1)+(2)) / ((1)+(2)+(3)), both without the last lag.

The table is the **Stage 3** table, not Stage 4's: Stage 4 drops one-
alternative sets (count 2) and waiting-time outliers (the longest ignores).

Customer wait (measure (a))
---------------------------
wait_mean / wait_sd / wait_max / n_answered_turns over every agent reply that
answered a pending customer turn (choice moment or not): reply end_time minus
the end_time of the turn's first message, with Stage 3's pending-turn rule
(events with end_time < T; pending = type-1 at or after the session's previous
reply). Never-answered last-lag turns have no reply and are not in it.

Agent performance
-----------------
A session counts as **served** by an agent if the agent sent it at least one
reply. Agent id 1 (system placeholder) is excluded.

    agent_n_sessions         sessions served
    agent_active_hours       calendar hours (end_time // 3600, local wall clock)
                             with at least one reply by the agent
    agent_throughput         sessions served per active hour, each session
                             counted once = agent_n_sessions / agent_active_hours
    agent_throughput_touched the literal "group by agent and hour" version: mean
                             over active hours of the unique sessions replied to
                             in that hour - a session spanning k hours counts k
                             times, so slow agents get extra credit
    agent_mean_los           mean LOS over the agent's served sessions (sec).
                             LOS = last minus first event of the session's events
                             carrying this agent's id (Stage 1 propagates the
                             agent id onto the subsession's customer messages, so
                             a transferred session splits between its agents).
                             The first event is the agent-visible moment (Stage 1
                             type-7 fix). chat_end_time is NOT used - it is a
                             timeout stamp ~20 min after the last activity.
    agent_median_los         the median, for reference
    agent_inv_los            3600 / agent_mean_los = sessions per hour
                             (1 / mean, not mean of 1/LOS, which blows up on
                             very short sessions)

Both are whole-period agent traits: they include work after any given choice
moment. throughput ~ average concurrency x 1/LOS (Little's law).

Inputs (all read from the repo root)
------------------------------------
    df_choicesets_<date>.csv       Stage 3 output (newest by default)
    df_exploded_all_data.csv       Stage 2 - the reply and agent behind each choice set
    df_1_not_merged_2_merged.csv   Stage 1 - the event stream
    merged_session.csv             session outcome fields

Usage
-----
    python src/stage_5_performance_tables.py
    python src/stage_5_performance_tables.py --choicesets df_choicesets_17_08_2026.csv
"""

import argparse
import glob
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

os.chdir(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)  # repo root (script lives in src/)

DEFAULT_EVENTS = "df_1_not_merged_2_merged.csv"
DEFAULT_EXPLODED = "df_exploded_all_data.csv"
DEFAULT_SESSIONS = "merged_session.csv"
PLACEHOLDER_REP = 1  # id_rep = 1 is the system placeholder, not an agent

COUNT_COLS = [
    "n_chosen_competing",
    "n_chosen_alone",
    "n_ignored",
    "n_ignored_last_lag",
]
SH = np.int64(1) << 31  # epoch seconds (< 2^31) never collide with the session code


def log(msg=""):
    print(msg, flush=True)


def newest_choicesets() -> str:
    files = sorted(glob.glob("df_choicesets_*.csv"), key=os.path.getmtime)
    if not files:
        sys.exit("No df_choicesets_*.csv found in the repo root.")
    return files[-1]


def pack(code, t) -> np.ndarray:
    """(session code, epoch second) -> one sortable int64 key."""
    return np.asarray(code, dtype="int64") * SH + np.asarray(t, dtype="int64")


def same_session(keys: np.ndarray, idx: np.ndarray, code: np.ndarray) -> np.ndarray:
    """True where keys[idx] exists and belongs to the session `code`."""
    ok = (idx >= 0) & (idx < len(keys))
    return ok & (keys[np.clip(idx, 0, len(keys) - 1)] // SH == code)


def describe(s: pd.Series, fmt: str = ".2f") -> str:
    s = s.dropna()
    return (
        f"mean {s.mean():{fmt}}, median {s.median():{fmt}}, "
        f"p10 {s.quantile(0.1):{fmt}}, p90 {s.quantile(0.9):{fmt}}"
    )


# ------------------------------------------------------------------
# 1. every agent reply: its pending turn (Stage 3's rule)
# ------------------------------------------------------------------
def build_replies(ev: pd.DataFrame, k1: np.ndarray, k2: np.ndarray) -> pd.DataFrame:
    """One row per agent reply (type 2) with its pending customer turn.

    Stage 3's rule: look at the session's events with end_time < T; the pending
    turn is the type-1 messages at or after the last earlier reply (any agent).
        n_pending      messages in that turn (0 = the reply answered nothing new)
        turn_start     end_time of the turn's first message
        any_t1_before  the session had some customer message before T (Option 3)
        wait           T - turn_start where n_pending > 0
    """
    r = ev.loc[
        ev["event_type"] == 2, ["event_id", "id_session", "id_rep", "end_time", "flag", "code"]
    ].reset_index(drop=True)
    c = r["code"].to_numpy("int64")
    kr = pack(c, r["end_time"])
    base = c * SH

    i2 = np.searchsorted(k2, kr, side="left") - 1  # last reply with end_time < T
    has_prev = same_session(k2, i2, c)
    lo_key = np.where(has_prev, k2[np.clip(i2, 0, len(k2) - 1)], base)
    lo = np.searchsorted(k1, lo_key, side="left")  # first type-1 at/after that reply
    hi = np.searchsorted(k1, kr, side="left")  # type-1 with end_time < T end here
    n_pending = hi - lo
    first_t1 = np.searchsorted(k1, base, side="left")

    r["n_pending"] = n_pending
    r["turn_start"] = np.where(n_pending > 0, k1[np.clip(lo, 0, len(k1) - 1)] % SH, -1)
    r["any_t1_before"] = hi > first_t1
    r["wait"] = np.where(n_pending > 0, r["end_time"] - r["turn_start"], np.nan)
    return r


# ------------------------------------------------------------------
# 2. the four prioritization counts per (session, agent)
# ------------------------------------------------------------------
def build_counts(
    cs: pd.DataFrame,
    replies: pd.DataFrame,
    expl: pd.DataFrame,
    sess_index: pd.Index,
    k2: np.ndarray,
) -> pd.DataFrame:
    size = cs.groupby("choice_set")["choice_set"].transform("size")
    set_rep = cs["choice_set"].map(expl["id_rep"])
    chosen = cs["chosen"].to_numpy() == 1

    # Last lag: no agent reply to this session at or after T.
    code = sess_index.get_indexer(cs["id_session"])
    if (code < 0).any():
        sys.exit(f"{int((code < 0).sum())} choice-set rows have a session missing from the events")
    j = np.searchsorted(k2, pack(code, cs["chosen_time"]), side="left")
    answered_later = same_session(k2, j, code)

    s3 = pd.DataFrame(
        {
            "id_session": cs["id_session"].to_numpy(),
            "id_rep": set_rep.to_numpy(),
            "n_chosen_competing": chosen & (size.to_numpy() > 1),
            "n_chosen_alone": chosen & (size.to_numpy() == 1),
            "n_ignored": ~chosen & answered_later,
            "n_ignored_last_lag": ~chosen & ~answered_later,
        }
    )

    # Replies that never became a choice moment (Stage 2 keeps only replies with
    # >1 concurrent session): a choice of this session, made alone, if they
    # answered a waiting turn - or, as Stage 3's Option 3, a flag=1 re-engagement
    # of a session that had a customer message before.
    in_stage2 = replies["event_id"].isin(expl["event_id"])
    outside = replies[~in_stage2]
    pending = outside["n_pending"] > 0
    reengage = ~pending & (outside["flag"] == 1) & outside["any_t1_before"]
    counted = outside[pending | reengage]
    extra = pd.DataFrame(
        {
            "id_session": counted["id_session"].to_numpy(),
            "id_rep": counted["id_rep"].to_numpy(),
            "n_chosen_competing": False,
            "n_chosen_alone": True,
            "n_ignored": False,
            "n_ignored_last_lag": False,
        }
    )

    n_chosen = int(chosen.sum())
    log(f"   Stage 3 rows: {len(cs):,} in {cs['choice_set'].nunique():,} sets")
    log(
        f"     chosen {n_chosen:,}: competing {int(s3['n_chosen_competing'].sum()):,}, "
        f"alone {int(s3['n_chosen_alone'].sum()):,}"
    )
    log(
        f"     ignored {int((~chosen).sum()):,}: outside the last lag "
        f"{int(s3['n_ignored'].sum()):,}, inside {int(s3['n_ignored_last_lag'].sum()):,} "
        f"({100 * s3['n_ignored_last_lag'].sum() / max(int((~chosen).sum()), 1):.1f}%)"
    )
    log(
        f"   agent replies: {len(replies):,}; choice moments in Stage 2: {int(in_stage2.sum()):,}; "
        f"outside Stage 2: {len(outside):,}"
    )
    log(
        f"     outside Stage 2 -> counted as chosen alone: {len(counted):,} "
        f"(answered a waiting turn {int(pending.sum()):,}, flag=1 re-engagement "
        f"{int(reengage.sum()):,}); not counted (nothing to answer - proactive opener): "
        f"{len(outside) - len(counted):,}"
    )
    no_rep = int(set_rep.isna().sum())
    if no_rep:
        log(f"   [WARN] {no_rep:,} Stage 3 rows whose choice set is missing from Stage 2")

    both = pd.concat([s3, extra], ignore_index=True)
    both[COUNT_COLS] = both[COUNT_COLS].astype("int64")
    return both.groupby(["id_session", "id_rep"], as_index=False)[COUNT_COLS].sum()


def add_ratios(t: pd.DataFrame) -> pd.DataFrame:
    total = t[COUNT_COLS].sum(axis=1)
    t["n_choice_events"] = total
    denom = total.where(total > 0)
    for col in COUNT_COLS:
        t["r_" + col[2:]] = t[col] / denom
    c1, c2, c3 = t["n_chosen_competing"], t["n_chosen_alone"], t["n_ignored"]
    t["chosen_vs_ignored"] = c1 / (c1 + c3).where(c1 + c3 > 0)
    t["chosen_vs_ignored_incl_alone"] = (c1 + c2) / (c1 + c2 + c3).where(c1 + c2 + c3 > 0)
    return t


def wait_stats(replies: pd.DataFrame, by: str) -> pd.DataFrame:
    w = replies[replies["n_pending"] > 0]
    return w.groupby(by)["wait"].agg(
        wait_mean="mean", wait_sd="std", wait_max="max", n_answered_turns="size"
    )


# ------------------------------------------------------------------
# 3. session table
# ------------------------------------------------------------------
def build_session_table(
    ev: pd.DataFrame, pairs: pd.DataFrame, replies: pd.DataFrame, sessions_path: str
) -> pd.DataFrame:
    g = ev.groupby("id_session")
    real_rep = replies[replies["id_rep"] != PLACEHOLDER_REP]
    t = pd.DataFrame(
        {
            "session_start": g["end_time"].min(),
            "session_end": g["end_time"].max(),
            "n_customer_msgs": ev.loc[ev["event_type"] == 1].groupby("id_session").size(),
            "n_agent_replies": replies.groupby("id_session").size(),
            "n_agents": real_rep.groupby("id_session")["id_rep"].nunique(),
            "first_agent": replies.sort_values(["id_session", "end_time"], kind="mergesort")
            .drop_duplicates("id_session")
            .set_index("id_session")["id_rep"],
        }
    )
    t.index.name = "id_session"
    t["session_los"] = t["session_end"] - t["session_start"]
    for col in ("n_customer_msgs", "n_agent_replies", "n_agents"):
        t[col] = t[col].fillna(0).astype("int64")
    t["first_agent"] = t["first_agent"].astype("Int64")

    counts = pairs.groupby("id_session")[COUNT_COLS].sum()
    t = t.join(counts)
    t[COUNT_COLS] = t[COUNT_COLS].fillna(0).astype("int64")
    t = add_ratios(t)
    t = t.join(wait_stats(replies, "id_session"))
    t["n_answered_turns"] = t["n_answered_turns"].fillna(0).astype("int64")

    # outcome fields: final subsession for the outcome, first for the queue wait
    meta_cols = ["id_session", "subsession", "outcome", "answer_csat", "chat_sentiment", "queue_time"]
    s = pd.read_csv(
        sessions_path, skipinitialspace=True, usecols=lambda c: c.strip() in meta_cols
    )
    s.columns = s.columns.str.strip()
    s = s[s["outcome"] != 4].sort_values(["id_session", "subsession"], kind="mergesort")
    last = s.drop_duplicates("id_session", keep="last").set_index("id_session")
    first = s.drop_duplicates("id_session", keep="first").set_index("id_session")
    t["outcome"] = last["outcome"].reindex(t.index).astype("Int8")
    t["answer_csat"] = last["answer_csat"].reindex(t.index).astype("Int8")
    t["chat_sentiment"] = last["chat_sentiment"].reindex(t.index)
    t["queue_time"] = first["queue_time"].reindex(t.index).astype("Int32")
    unmatched = int(t["outcome"].isna().sum())
    if unmatched:
        log(f"   [INFO] {unmatched:,} sessions not found in {sessions_path}")
    return t.reset_index()


# ------------------------------------------------------------------
# 4. agent table
# ------------------------------------------------------------------
def build_agent_table(
    ev: pd.DataFrame, pairs: pd.DataFrame, replies: pd.DataFrame, expl: pd.DataFrame
) -> pd.DataFrame:
    e = ev.loc[ev["id_rep"] != PLACEHOLDER_REP].assign(
        is_reply=lambda d: (d["event_type"] == 2).astype("int64")
    )
    spell = e.groupby(["id_rep", "id_session"]).agg(
        first=("end_time", "min"),
        last=("end_time", "max"),
        n_replies=("is_reply", "sum"),
    )
    served = spell[spell["n_replies"] > 0]
    los = served["last"] - served["first"]

    r = replies[replies["id_rep"] != PLACEHOLDER_REP].assign(hour=lambda d: d["end_time"] // 3600)
    active_hours = r.groupby("id_rep")["hour"].nunique()
    touched = r.drop_duplicates(["id_rep", "hour", "id_session"]).groupby("id_rep").size()

    a = pd.DataFrame(
        {
            "agent_n_sessions": served.groupby(level="id_rep").size(),
            "agent_active_hours": active_hours,
        }
    )
    a.index.name = "id_rep"
    a["agent_throughput"] = a["agent_n_sessions"] / a["agent_active_hours"]
    a["agent_throughput_touched"] = touched.reindex(a.index) / a["agent_active_hours"]
    a["agent_mean_los"] = los.groupby(level="id_rep").mean()
    a["agent_median_los"] = los.groupby(level="id_rep").median()
    a["agent_inv_los"] = 3600 / a["agent_mean_los"].where(a["agent_mean_los"] > 0)

    counts = pairs[pairs["id_rep"] != PLACEHOLDER_REP].groupby("id_rep")[COUNT_COLS].sum()
    a = a.join(counts)
    a[COUNT_COLS] = a[COUNT_COLS].fillna(0).astype("int64")
    a = add_ratios(a)
    a = a.join(wait_stats(r, "id_rep"))
    a["n_answered_turns"] = a["n_answered_turns"].fillna(0).astype("int64")

    # Little's law sanity check: implied concurrency vs. workload at choice moments
    implied_L = a["agent_throughput"] / a["agent_inv_los"]
    mean_workload = expl[expl["id_rep"] != PLACEHOLDER_REP].groupby("id_rep")["workload"].mean()
    both = pd.concat([implied_L, mean_workload], axis=1, keys=["L", "w"]).dropna()
    log(
        f"   Little's law: implied concurrency (throughput / inv_los) {describe(implied_L)}; "
        f"corr with the agent's mean workload at choice moments = {both['L'].corr(both['w']):.2f}"
    )
    return a.reset_index()


# ------------------------------------------------------------------
# 5. checks
# ------------------------------------------------------------------
def check_against_stage3(cs: pd.DataFrame, replies: pd.DataFrame, expl: pd.DataFrame) -> None:
    """The pending-turn rule here must reproduce Stage 3 on its own chosen rows."""
    ch = cs[cs["chosen"] == 1]
    rid = ch["choice_set"].map(expl["event_id"])
    rp = replies.set_index("event_id").reindex(rid.to_numpy())
    normal = (rp["n_pending"] > 0).to_numpy()
    n_bad = int((rp["n_pending"].to_numpy()[normal] != ch["n_messages"].to_numpy()[normal]).sum())
    w_bad = int((rp["wait"].to_numpy()[normal] != ch["waiting_time"].to_numpy()[normal]).sum())
    tag = "[OK]  " if n_bad == 0 and w_bad == 0 else "[FAIL]"
    log(
        f"   {tag} pending turn vs Stage 3 on {int(normal.sum()):,} normal chosen rows: "
        f"n_messages mismatches {n_bad:,}, waiting_time mismatches {w_bad:,}"
    )
    log(f"         (skipped {int((~normal).sum()):,} Option-3 chosen rows - nothing pending)")


def main():
    ap = argparse.ArgumentParser(description="Stage 5 - prioritization and performance tables")
    ap.add_argument("--choicesets", default=None, help="Stage 3 table (default: newest)")
    ap.add_argument("--events", default=DEFAULT_EVENTS, help="Stage 1 event stream")
    ap.add_argument("--exploded", default=DEFAULT_EXPLODED, help="Stage 2 exploded table")
    ap.add_argument("--sessions", default=DEFAULT_SESSIONS, help="merged_session.csv")
    ap.add_argument("--out-sessions", default=None, help="default: df_session_prio_<today>.csv")
    ap.add_argument("--out-agents", default=None, help="default: df_agent_perf_<today>.csv")
    args = ap.parse_args()

    t0 = time.time()
    today = datetime.today().strftime("%d_%m_%Y")
    cs_path = args.choicesets or newest_choicesets()
    out_s = args.out_sessions or f"df_session_prio_{today}.csv"
    out_a = args.out_agents or f"df_agent_perf_{today}.csv"
    for p in (cs_path, args.events, args.exploded, args.sessions):
        if not os.path.exists(p):
            sys.exit(f"Missing input: {p}")

    log("\n==============================")
    log("STAGE 5 - PERFORMANCE TABLES")
    log("==============================")
    log(f"choice sets : {cs_path}")
    log(f"events      : {args.events}")
    log(f"exploded    : {args.exploded}")
    log(f"sessions    : {args.sessions}")
    log(f"outputs     : {out_s}, {out_a}\n")

    log("[1/6] loading the event stream...")
    ev = pd.read_csv(
        args.events, usecols=["event_id", "id_session", "id_rep", "event_type", "end_time", "flag"]
    )
    ev = ev[ev["event_type"].isin([1, 2])].reset_index(drop=True)
    codes, uniq = pd.factorize(ev["id_session"])
    ev["code"] = codes
    sess_index = pd.Index(uniq)
    t1 = ev[ev["event_type"] == 1]
    t2 = ev[ev["event_type"] == 2]
    k1 = np.sort(pack(t1["code"], t1["end_time"]))
    k2 = np.sort(pack(t2["code"], t2["end_time"]))
    log(f"   {len(ev):,} events ({len(t1):,} customer, {len(t2):,} agent), {len(uniq):,} sessions")

    log("\n[2/6] loading the choice-set table and Stage 2's choice moments...")
    cs = pd.read_csv(
        cs_path,
        usecols=["choice_set", "id_session", "chosen", "chosen_time", "waiting_time", "n_messages"],
    )
    expl = pd.read_csv(args.exploded, usecols=["index", "id_rep", "event_id", "workload"])
    expl = expl.drop_duplicates("index").set_index("index")
    log(f"   {len(cs):,} choice-set rows; {len(expl):,} choice moments")

    log("\n[3/6] the pending turn of every agent reply...")
    replies = build_replies(ev, k1, k2)
    check_against_stage3(cs, replies, expl)
    log(f"   customer wait over answered turns (sec): {describe(replies['wait'], '.0f')}")

    log("\n[4/6] the four prioritization counts per (session, agent)...")
    pairs = build_counts(cs, replies, expl, sess_index, k2)

    log("\n[5/6] session table...")
    st = build_session_table(ev, pairs, replies, args.sessions)
    has = st["n_choice_events"] > 0
    log(f"   {len(st):,} sessions; with at least one choice event: {int(has.sum()):,}")
    for col in ["r_chosen_competing", "r_chosen_alone", "r_ignored", "r_ignored_last_lag"]:
        log(f"   {col:28s} {describe(st[col])}")
    log(f"   {'chosen_vs_ignored':28s} {describe(st['chosen_vs_ignored'])}  "
        f"(defined on {int(st['chosen_vs_ignored'].notna().sum()):,} sessions)")
    tot = st[COUNT_COLS].sum()
    log("   totals: " + ", ".join(f"{c} {int(v):,}" for c, v in tot.items()))
    ratio_sum = st.loc[has, [f"r_{c[2:]}" for c in COUNT_COLS]].sum(axis=1)
    log(f"   {'[OK]  ' if np.allclose(ratio_sum, 1) else '[FAIL]'} the four ratios sum to 1 on every session")

    log("\n[6/6] agent table...")
    at = build_agent_table(ev, pairs, replies, expl)
    log(f"   {len(at):,} agents")
    for col in ["agent_n_sessions", "agent_active_hours", "agent_throughput",
                "agent_throughput_touched", "agent_mean_los", "agent_inv_los", "r_ignored"]:
        log(f"   {col:26s} {describe(at[col])}")
    log(
        f"   corr(agent_throughput, agent_inv_los) = "
        f"{at['agent_throughput'].corr(at['agent_inv_los']):.2f}; "
        f"corr(agent_throughput, agent_throughput_touched) = "
        f"{at['agent_throughput'].corr(at['agent_throughput_touched']):.2f}"
    )
    small = int((at["agent_n_sessions"] < 50).sum())
    log(f"   [INFO] {small} agents served fewer than 50 sessions - noisy; filter on agent_n_sessions")

    st.to_csv(out_s, index=False)
    at.to_csv(out_a, index=False)
    log(f"\nwrote {out_s} ({len(st):,} x {st.shape[1]}) and {out_a} ({len(at):,} x {at.shape[1]})")
    log(f"Stage 5 done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
