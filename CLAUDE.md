# CLAUDE.md — Service Systems Research Pipeline

Context for continuing work on the data pipeline. Read this first when resuming.

---

## Research Goal

Model **how customer-service agents prioritize which waiting customer to respond to next**, using **conditional logistic regression** over choice sets.

- Agents handle several chat sessions in parallel. Each time an agent sends a reply, they implicitly **chose** one waiting customer over the others.
- A **choice set** = all sessions waiting for the same agent at the moment of an agent reply. Exactly one alternative is `chosen = 1`; the rest are `chosen = 0`.
- The model tests whether agents deviate from FIFO and instead prioritize by **waiting time, message volume (n_messages), sentiment, workload**, etc.
- Final output: one row per alternative per choice set, suitable for conditional logit estimation.

See `data_documentation.md` for the full field/dictionary reference and `README.md` for the public-facing project description.

---

## Repo layout

Code, docs, and the checker live in subfolders; **data CSVs stay in the repo root** (gitignored). Scripts `chdir` to the repo root at startup, so all the bare data filenames below resolve there regardless of where a script physically sits.

```
src/          stage_1/2/3 + agent_unification.py + run_pipeline.py (orchestrator)
validation/   official_checker_18_04.py + Algorithem_Checker.txt
docs/         data_documentation.md + reference PDFs
notebooks/    Choiceset_error_analysis.ipynb  (left in root historically; reads data from root)
<root>/       README.md, CLAUDE.md, *.csv data (raw / interim / output)
```

## Pipeline Overview (3 stages + checker)

Raw input: `raw_events_17_06.csv` (event-level, clean column names + `silent_abandonment_bool`) and `merged_session.csv` (session-level time windows). `merged_session_events.csv` is the older raw input, superseded.

> **`src/run_pipeline.py` auto-chains all three stages** (Stage 1 → 2 → 3) as subprocesses, streaming output to console + a timestamped log. Run from the repo root: `python src/run_pipeline.py` (or `--start-stage 3` to reuse existing Stage 1/2 outputs). Intermediate CSVs are written with the names the next stage expects, so no manual renaming.

| Stage | Script (`src/`)                                | Reads                                                                                                            | Writes                                                                          |
| ----- | ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| 1     | `stage_1_cleaning_and_unification.py`          | `raw_events_17_06.csv`                                                                                         | `df_after_stage1_<date>.csv` (orchestrator: `df_1_not_merged_2_merged.csv`) |
| 2     | `stage_2_concurrencies_and_explode.py`         | `df_1_not_merged_2_merged.csv`, `merged_session.csv`                                                         | `df_exploded_all_data.csv`, `before_third_stage_all_data.csv`               |
| 3     | `stage_3_creating_choicesets_from_exploded.py` | `df_1_not_merged_2_merged.csv`, `df_exploded_all_data.csv`                                                   | `df_choicesets_<date>.csv`                                                    |
| 4     | `stage_4_analysis_prep.py`                     | `df_choicesets_<date>.csv` (newest by default), `df_1_not_merged_2_merged.csv`, `df_exploded_all_data.csv`, `merged_session.csv` | `df_reg_ready_<date>.csv`                                                     |
| 5     | `stage_5_performance_tables.py`                | `df_choicesets_<date>.csv` (newest by default), `df_1_not_merged_2_merged.csv`, `df_exploded_all_data.csv`, `merged_session.csv` | `df_session_prio_<date>.csv`, `df_agent_perf_<date>.csv`                      |
| ✓    | `validation/official_checker_18_04.py`         | `df_choicesets_<date>.csv` (newest by default), `df_1_not_merged_2_merged.csv`, `df_exploded_all_data.csv` | validation report (stdout)                                                      |

Stages 4 and 5 are **not** part of `run_pipeline.py` — they are post-pipeline steps, run by hand like the checker. Stage 5 reads the **Stage 3** table, not Stage 4's.

---

## Stage 1 — Cleaning, sorting, unifying consecutive agent messages

`stage_1.py`. Sequence in `main()`:

1. **`clean_data`** — drops `outcome == 4` (known abandonment) and `event_type` 8/9 (parallel-chat overhead). **Decision: dropping `outcome == 4` is intended and settled — known abandonment is excluded from the choice model.** NOTE: the log line says "Removed silent abandonment" but it is actually removing **known** abandonment (outcome=4); the log message wording should be corrected. `event_type == 7` is NOT dropped here.
2. **`rep_fix`** — early customer messages carry placeholder `id_rep = 1` (before agent assignment). Per `(id_session, subsession)`, the first real (non-1) `id_rep` is propagated back to replace the 1s.
3. **`event_type_7_fix`** — type=7 ("customer leaves queue") marks when the agent *first sees* the session. For each type=1 immediately followed by type=7 in the same session, copy the type=7 `end_time`/`end_date` onto the type=1 row, then **drop all type=7 rows**. This makes Stage 3's `waiting_time` start from the moment the agent could act.
4. **Agent-message unification** — calls `unify_agent_messages()` from `agent_unification.py`. This replaces the old session-perspective merge. See below.
5. **`event_id`** — assigned after unification on the final sorted output (`index + 1`).

**Expected sort for downstream:** `id_rep` asc, `end_time` asc, `event_type` desc. (Stage 3 re-sorts to `id_session, end_time, event_type desc` on load.)

---

## Agent-message unification — `agent_unification.py`

Replaces the old session-perspective merge (which sorted by `id_session, end_time` and merged consecutive same-type rows within a session). The old approach was wrong because agents handle multiple sessions concurrently — two agent messages consecutive within a session may have an intervening reply to a different session, representing a separate agent decision.

### New logic (agent-perspective)

Two type-2 rows merge if and only if:

1. Same `id_rep` (same agent)
2. Same `id_session` (same session)
3. No **same-session type-1** between them (visitor replied — new turn)
4. No **different-session type-2** between them (agent chose to reply elsewhere)

Type-1 events from **other** sessions are ignored — they are not agent actions.

**Implementation (two-step merge groups):**

- **Step A — within-session runs:** Sort all events by `(id_rep, id_session, end_time, event_type desc)`. Within each `(id_rep, id_session)`, a new run starts when `event_type` changes. This catches same-session type-1 breaks. Other-session events are invisible here (different `id_session` group in the sort).
- **Step B — agent-timeline groups:** Among type-2 rows sorted by `(id_rep, end_time)`, a new group starts when `id_rep` or `id_session` changes. This catches different-session type-2 breaks.
- **Final group** breaks when either step triggers.

**Tie-breaking:** `event_type desc` ensures type-2 sorts before type-1 at the same `end_time` (agent was already sending when visitor message arrived simultaneously).

**Merge operation:** SUM `sentiment, duration, number_words`; keep first-row values for everything else. MAX of `flag`.

### `flag` column

Binary column added to every row (0 for non-type-2). For type-2 rows:

- `flag = 1` when the row **would have been merged** under the old session-perspective logic (consecutive type-2 in session order) but is **NOT merged** under the new agent-perspective logic (agent's previous type-2 action was in a different session).
- Computed as: `would_merge_old AND would_NOT_merge_new`.

### Functions

| Function                      | Role                                                      |
| ----------------------------- | --------------------------------------------------------- |
| `compute_flag(df)`          | Computes flag column before unification                   |
| `_assign_merge_groups(df)`  | Two-step group assignment (returns groups + type-2 index) |
| `_merge_group(group, cols)` | Collapses one group into one row                          |
| `unify_agent_messages(df)`  | Main entry point called from`stage_1.py`                |

---

## Stage 2 — Concurrencies & exploded table

`stage_2_concurrencies_and_explode.py`.

- **Concurrency now computed from scratch** (the old precomputed `aggregated_df_11_5.csv` path was removed). For each agent reply (type=2), find all sessions of the same `id_rep` where `queue_exit_time < reply_end_time <= chat_end_time` → `concurrent_sessions`. Implemented with per-agent pre-grouped numpy arrays for speed (~14 sec on full data). **`outcome == 4` (known-abandonment) sessions are dropped from the concurrency pool first** (aligns with Stage 1, which drops them from the events).
  - **Lower bound = `queue_exit_time` (assignment / agent-visible moment), strict `<`.** NOT `chat_start_time` (when the customer *sent* their first message). The pre-assignment queue wait is irrelevant to this agent's choices — the session was not yet on their plate. Empirically `chat_start_time` = the first message's `start_time` (84.8% exact), and `assignment = chat_start_time + queue_time = queue_exit_time` (arithmetic identity, ±1 s). This mirrors Stage 1's type=7 fix (which already pins `waiting_time` to the agent-visible moment) — Stage 2 now agrees. **Verified safe: 0 new no-chosen sets** (an agent is never assigned a session *after* replying to it, so `queue_exit < reply` always holds for the chosen session). Effect on `workload`: mean 6.60 → 6.25 (~5% lower; median/p90 unchanged) — a real covariate shift, so results are **not** comparable across this change. **Sentinel note:** `outcome==4` sessions have `queue_exit_time == 0` (never assigned) — a bijection — so dropping them also removes every 0-sentinel, making `queue_exit_time` universally valid with no fallback needed.
  - **Upper bound `<=` (not strict `<`) — same-second boundary fix.** `chat_end_time` is whole-second, so a reply can land on the exact second the session's metadata marks it closed. That session still had an open visitor turn the agent was answering, so it must count as a competing alternative. Strict `<` dropped it, producing a no-chosen set whose chosen session was excluded from its own concurrent list (Known Issue #6, "closed-but-active"). `<=` recovers ~53 such sessions. Replies landing *hours* after `chat_end` (~8 cases) stay excluded — genuinely stale metadata, not a boundary case.
- `workload = len(concurrent_sessions)` (raw concurrent-session count). **The earlier `/ 11` divisor was a mistake and has been removed.**
- Concurrency lists are kept as real Python lists in memory, so **no `literal_eval`** is needed before the explode.
- Keep only rows with **>1 concurrent session** (genuine choices).
- **Explode** `concurrent_sessions` → one row per alternative. `chosen = 1` where `concurrent_sessions == session_id_chosen`.
- **`flag` carried through:** the chosen agent reply's `flag` is carried onto the choice set so it survives the explode (replicated across all alternatives — it's a choice-set-level attribute of the agent's decision).

---

## Stage 3 — Building the choice-set regression table

`stage_3_creating_choicesets_from_exploded.py`. For each alternative (concurrent session) at a choice moment:

- Take that session's events before `row.time` (the choice moment).
- Find the **last agent reply** (type=2). Collect all type=1 messages with `end_time >= last_reply_time` = the **pending turn** (consecutive unanswered visitor messages). If no type=2, all type=1 are pending. The `>=` (not strict `>`) honors Stage 1's canonical sort on same-second ties: a visitor message sharing the reply's exact second sorts *after* the type=2, so it is pending; a strict `>` dropped it (this is what made choice_set 3996 a no-chosen set). Option 3 uses the same `>=` on its turn lower bound. (This is the "Problem 1" fix in Known Issues #7; the tie-break *ordering* itself — "Problem 2" — is still open.)
- **If no pending type=1 → skip the alternative** (agent had no unanswered message to act on). This is the main reason some alternatives produce no row.
- **Aggregate the pending turn into one row:**
  - SUM: `sentiment, duration, number_words, number_chars, number_lines` (`COLS_TO_SUM`)
  - `n_messages` = count of messages in the turn
  - DROP: `read_date, read_time, accept_date, accept_time, delay` (`COLS_TO_DROP`)
  - FIRST-row value for everything else. **This includes `sentiment_type`**, so on a
    multi-message turn it is the *first message's* type, while `sentiment` is the whole
    turn's sum — the two disagree on 67,558 rows of the Stage 4 table (4.9%; all
    multi-message). Don't model the raw column; use Stage 4's `sentiment_type_turn`.
- `waiting_time = choice_time − waiting_start`. `choice_time` is **always** `row.time` (= `T`, the choice moment); `waiting_start` is the **end_time of the FIRST pending message** on every normal alternative, and the **genuine reply** on an Option-3 row (see below). So the clock always *ends* at `T`; only where it *starts* differs.
- `chosen_time` = `choice_time` = `T` on every row — emitted as a column for the checker / sanity reconstruction. Note `chosen_time − end_time == waiting_time` holds for normal rows but **not** for Option-3 rows.
- Carries `choice_set` (= exploded row index), `chosen`, `chosen_time`, `workload`, `flag`.

### Option 3 — flag=1 re-engagement injection

A `flag=1` event is a choice moment whose **chosen** session has no pending visitor turn (the agent replied again to a session whose visitor said nothing new — see Agent-message unification). Left alone, Stage 3 would skip the chosen alternative and produce a **no-chosen choice set**. Instead, for the chosen alternative of a `flag=1` set (`row.flag == 1 and row.chosen == 1`), we **reconstruct the visitor turn from the session's genuine reply** and inject it as the `chosen=1` row:

- `last_type1_time` = end_time of the most recent type-1 in the session before `row.time`.
- `genuine_reply_time` = first type-2 **after** `last_type1_time` (the agent's first reply to that turn).
- turn = type-1 messages between the type-2 before the turn and `last_type1_time`.
- `n_messages` + summed covariates come from that turn (identical to what the session produced at its genuine reply).
- **`waiting_time = row.time − genuine_reply_time`** — the clock **ends at the choice moment `T`, like every other alternative in the set**, but **starts at the genuine reply** rather than at the turn's first message. Nothing is pending on this session, so there is no customer wait to measure; what the agent is responding to is **how long the session has sat untouched since they last dealt with it**. Both definitions are "how long this session has been in its current state at `T`": for a normal alternative that state ("has an unanswered message") began at the first pending message; for an Option-3 row the state ("answered, nothing pending") began at the genuine reply. **Decision (2026-08-04), replacing two earlier rules:** (i) the original `genuine_reply_time − first pending message` measured to the wrong *endpoint*, putting the chosen row on a different clock from its competitors — a conditional logit compares alternatives *within* a set, so that biases the `waiting_time` coefficient on precisely the rows that carry the choice; (ii) `T − first pending message` fixed the endpoint but double-counted the pre-reply wait the customer had already been relieved of. The current rule fixes the endpoint *and* starts the clock at the moment this session's state last changed.
- **Consequences of the split clock:**
  - `chosen_time` is now **constant within every choice set** (it previously varied on `flag=1` sets). Any remaining within-set variance in `chosen_time` is a genuine defect.
  - `waiting_time == chosen_time − end_time` **no longer holds on Option-3 rows** — `end_time` is still the first pending message (a real event attribute of the aggregated turn row, not overwritten), while the clock starts later. The invariant is `0 <= waiting_time < chosen_time − end_time` for these rows; the checker's whole-file pass bounds it and `validate_n_messages` verifies the exact value against the events.
  - The covariate still measures two different constructs across a `flag=1` set (customer-wait vs. agent-neglect). Use the `flag` column to interact or segment if that distinction matters to the estimate.
  - **Chained `flag=1` open question:** `genuine_reply_time` is the *first* type-2 after the last visitor message, so in a chain (reply → re-engage → re-engage) the second re-engagement's clock starts at the original genuine reply, not at the intervening re-engagement. That is what "since the genuine reply" means literally; if the intent is "since the agent last touched this session", it should be the max type-2 before `T` instead. Not currently distinguished.
- `workload` still comes from the current choice moment (`row.workload`) — it's a property of this choice set.
- Chained flag=1 events auto-resolve: all point at the same most-recent visitor turn, so no cross-choice-set caching is needed.
- Edge case: a chosen session with no type-1 at all before `row.time` cannot be reconstructed → stays no-chosen (rare).

---

## Stage 4 — Analysis prep (regression-ready table)

`src/stage_4_analysis_prep.py`. Post-pipeline; turns the Stage 3 table into the file the
conditional logit is estimated on. Run from the repo root:

```
python src/stage_4_analysis_prep.py                              # newest df_choicesets_*.csv
python src/stage_4_analysis_prep.py --choicesets df_choicesets_17_08_2026.csv
python src/stage_4_analysis_prep.py --drop-no-chosen --fcfs-basis end_time
python src/stage_4_analysis_prep.py --words-cap 200 --sentiment-cap 3
```

Listed in **execution order** (the order the `[n/15]` steps print; #13–#14 below are the
current output `df_reg_ready_13_10_2026.csv`, 86 columns — see the end of #14). Numbers are from
`df_choicesets_17_08_2026.csv` → `df_reg_ready_03_10_2026_v2.csv` (the current output: 56
columns — the previous 55 plus `sentiment_raw` from the new sentiment cap; verified against
`df_reg_ready_03_10_2026.csv`: `sentiment` is the only column that changed, nothing else
moved).

**Convention — transforms apply to the turn.** A choice-set row is one pending *turn*, so any
cap / truncation / recode of a covariate (לקטום etc.) applies to the **row value**, not to the
individual messages inside it, unless explicitly stated otherwise. (The first `number_words`
cap was built per message and had to be redone — see #9.)

**Linking a row back to its messages.** A row's `event_id` is the turn's **first** customer
message (Stage 3 keeps first-row values) and `n_messages` is the turn length. The turn's
messages are contiguous in the session's customer-message order (sort the Stage 1 event
stream's type-1 rows by `id_session, end_time, event_id`), so the turn = that first message
plus the next `n_messages − 1`. Re-summing `sentiment` this way matched Stage 3's stored value
on **all** 1,372,356 rows.

1. **Size filter** — keeps only choice sets with **>1 alternative row**. A one-alternative
   stratum has a likelihood contribution of exactly 1 (zero information) — Known Issue #9.
   1,872,830 → **647,223 sets**, 2,624,571 → **1,398,964 rows** (mean 2.16 alternatives/set,
   max 7).
2. **Waiting-time outlier removal** (Nadav, `cae8d11`) — global P99 of `waiting_time` over the
   size-filtered rows (**6002 s**); a row at/above it is an outlier. If the outlier is the
   **chosen** row, or its set has exactly 2 rows, the whole choice set goes; otherwise only
   that alternative is dropped. 13,992 outlier rows → 12,088 sets dropped whole (6,149 by the
   2-row rule, 5,939 by the chosen rule) + 1,283 single rows from 1,170 sets; ~1.9% of rows.
   The size filter is then **re-applied**, dropping the 100 sets a partial removal left with
   one row. Final: **635,035 sets, 1,372,356 rows**; 481 no-chosen strata remain and are kept
   unless `--drop-no-chosen` (clogit drops them anyway).
   *Why it runs here, not last:* it originally ran as the final step, after `set_size` and
   `FCFS` were computed. In every partially trimmed set the removed outlier was the
   longest-waiting row, i.e. the FCFS row, so all 1,170 of them ended with **no FCFS row** and
   a stale `set_size`, and 100 became singletons. Running it before anything set-dependent
   fixes all three. Every later step is row-level, so nothing else is affected by the move
   (verified: vs the old output, only `set_size`/`FCFS`/`fcfs_rank` differ, on 2,203 rows).
   *QA:* the rule was re-derived for every one of the 647,223 sets and compared with the
   output — **0 mismatches**. Hand-check examples (all one chosen row, `flag = 0`, one rule
   each): **878211** — 2 rows, the non-chosen row is the outlier (13,315 s) → whole set gone;
   **1060756** — 3 rows, the chosen row is the only outlier (7,162 s) → whole set gone;
   **923962** — 3 rows, one non-chosen outlier (9,059 s) → that row gone, set survives with 2
   rows and FCFS moves to the 80 s row.
3. **`FCFS`** — 1 on the longest-waiting alternative (what FIFO would pick), plus `fcfs_rank`.
   Basis is `waiting_time` (max), which on a normal row is exactly `argmin(end_time)`; it
   differs only on Option-3 rows, where the pipeline deliberately measures from the genuine
   reply. `--fcfs-basis end_time` gives the literal earliest-message version.
   Observed FIFO compliance: **51.1%** of chosen rows (chance = 48.4%).
4. **`stickiness`** — 1 on the alternative that is the session the agent replied to at their
   **previous reply**, chosen or not (alternative-level, so it can actually enter a clogit).
   The lag is taken from the **event stream**, not from the choice-set table, because the
   agent's previous reply may never have become a choice moment (Stage 2 keeps only
   replies with >1 concurrent session) or may be the chosen row of a no-chosen set.
   Companions: `stickiness_streak` (consecutive prior replies to that session) and
   `prev_reply_gap` (seconds since the agent's previous reply — lets a "previous" reply from
   another shift be excluded). Post-unification, two agent-timeline-consecutive type-2 rows to
   the same session are always separated by a visitor turn, so a streak is genuinely "came
   back turn after turn". This step also attaches `shift_id` / `time_in_shift` (see #8).
   **To be redesigned — see Known Issue #13.**

   **Session-progress columns — naming.** Six columns, named `session_progress_<what>_<who>`:
   `<what>` is `total` (messages in the whole session), `left` (messages still to come after
   this turn) or `pct` (share done as of this turn, 0–1); `<who>` is `customers` (customer
   messages only) or `all_msg` (customer messages **and** agent replies). Renamed on
   2026-09-26 because the old names were easy to confuse — older CSVs use the old names:

   | New | Old |
   |---|---|
   | `session_progress_total_customers` | `session_msgs_total` |
   | `session_progress_left_customers` | `session_progress` |
   | `session_progress_pct_customers` | `session_progress_pct` |
   | `session_progress_total_all_msg` | `session_msgs_all` |
   | `session_progress_left_all_msg` | `session_msgs_left` |
   | `session_progress_pct_all_msg` | `session_progress_perc` |

   All six are **look-ahead** variables (they use the session's future length, which the agent
   cannot know at `T`) — descriptive/segmentation use only, not clean controls.
5. **`session_progress_*_customers`** — counts **customer messages only**.
   `left = total − index_of_first_pending − n_messages` (matched by `event_id`);
   `pct = (total − left) / total`.
6. **`session_progress_*_all_msg`** — the same idea over **all** messages, both sides: e.g. 4
   more customer messages + 2 more agent replies → `left = 6`.
   `pct = (index_of_first_pending + n_messages) / total` is the share of the whole two-sided
   conversation completed as of this turn (0.7 = 70% through; 1.0 = this turn closes the
   session). Agent replies are counted **after Stage 1's unification**, so consecutive agent
   messages to the same session that were merged count as one reply. Index arithmetic is the
   same as #5, on Stage 1's canonical sort (`id_session, end_time asc, event_type desc`) so a
   same-second agent reply sits *before* the visitor message, exactly as Stage 3 assumes. The
   turn is contiguous in the all-message ordering by construction (an agent reply in between
   would have ended it).
7. **`n_prior_agent_replies` / `time_since_agent_last_replied`** — alternative-varying, no
   look-ahead: agent replies to that session strictly before `T` (conversation depth — the
   clean counterpart of `session_progress_left_customers`) and `T` minus the last of them (neglect time — the
   continuous generalisation of `stickiness` and of the Option-3 clock; NA on the 20.1% of rows
   where the agent has not replied in that session yet). One global `searchsorted` over a
   packed `session_code << 31 | end_time` key.
8. **Clock context** — `hour`, `day_band` (night/morning/afternoon/evening), `is_night`, `dow`,
   plus `shift_id` and `time_in_shift` (a gap > `SHIFT_GAP_SEC` = 60 min in an agent's reply
   timeline ends a shift; 24,865 shifts, median `time_in_shift` 1.2 h). The epoch columns are
   the local wall clock stored as UTC, so the hour is a plain modulo — but whether that wall
   clock is the contact centre's local time is unconfirmed with the data provider.
9. **`number_words` truncation — turn-wise** — a **turn** (= one choice-set row) with more
   than `--words-cap` (default **200**) words counts as 200 (לקטום). The cap is applied to the
   row's `number_words`, which is Stage 3's SUM over the whole pending turn, so **every row is
   at most 200** (a 3-message turn of 150 words each → 200). The untouched value is kept as
   **`number_words_raw`**. 1,627 rows (0.12%) are capped; max 2,014 → 200, mean 16.33 → 16.23.
   *History:* the first version capped each **message** at 200 and re-summed the turn, which
   left 1,052 rows above 200 (max 1,372). That misread the intended rule; it was replaced by
   the turn-wise cap and the `--words-cap-basis` option was removed.
10. **`sentiment` truncation — turn-wise** — a **turn** whose summed `sentiment` falls outside
    `--sentiment-cap` (default **±3**) is pulled to the bound (winsorized — **no row is
    dropped**). As with `number_words`, the cap is on the **row** value, i.e. Stage 3's SUM over
    the pending turn: a turn summing to −11 becomes −3, it is *not* capped per message and
    re-summed (that per-message variant is a different covariate — see Known Issue #14).
    The untouched value is kept as **`sentiment_raw`**.
    *Justification (distribution, not fit — the rule in #14):* on the Stage 4 table −3 and +3
    are **exactly** the 1st and 99th percentile of the row-level `sentiment` (raw range
    −34..+16, 71% zeros). 13,240 rows = **0.965%** are capped (8,035 below −3, 5,205 above +3);
    mean 0.0839 → 0.0917, sd 0.9069 → 0.7952. The bound is **hardcoded**, not re-estimated per
    run, so the covariate means the same thing across runs; the step logs the empirical P1/P99
    so a drift away from ±3 is visible.
    *No side effects:* `sentiment_type_turn` is the **sign** of this column and clipping never
    crosses zero, so it is identical either way (verified); no other Stage 4 step reads
    `sentiment`, and the checker re-sums `sentiment` against the **Stage 3** table, so it is
    unaffected.
11. **`sentiment_type_turn`** — `sentiment_type` for the **whole pending turn**, in the
    provider's codes (Dictionary 6: 1 positive, 2 negative, 3 neutral). Needed because Stage 3
    keeps the first message's `sentiment_type` but sums `sentiment` (see Stage 3). Per customer
    message, `sentiment_type` is **exactly the sign of `sentiment`** (verified on all 1.95M
    type-1 events; codes 4/5 "not relevant"/"unknown" never occur, so a 0 is a labelled
    *neutral*, not missing), so the turn's type is the sign of the summed `sentiment`.
    Equal to `sentiment_type` on every single-message row; differs on 67,558 multi-message rows
    (mostly first message neutral, turn net negative: 35,703, or net positive: 27,080). Counts:
    positive 255,809, negative 139,934, neutral 976,613. The original column is untouched.
    *Context (exploratory, not a decision):* `sentiment` is an integer score (row level −34..+16,
    71% zeros, the long tail is the negative one), and in a quick clogit with basic controls
    both negative **and** positive turns were chosen less often than neutral ones — so a single
    linear `sentiment` term mostly cancels out, and capping it barely changed anything. Using
    this column as a categorical with neutral (3) as reference is the same model as
    negative/positive dummies. The coding for the main model is still to be agreed with the
    advisor — see Known Issue #14 for the numbers and the suggested way to avoid a
    specification search.
12. **`sentiment_positive` / `sentiment_negative` / `sentiment_neutral`** — the same three
    categories as **0/1 dummies**, one per sign of the turn's summed `sentiment` (`> 0`, `< 0`,
    `== 0`): 255,809 / 139,934 / 976,613 rows (18.6% / 10.2% / 71.2%). Mutually exclusive and
    exhaustive — exactly one is 1 on every row and the three sum to 1 — so **only two may
    enter a clogit**; the third is the reference category and all three together are perfectly
    collinear (the step logs this as an `[INFO]`). Identical information to
    `sentiment_type_turn`, in the form a regression formula wants, which makes these the
    "dummies neg / pos" row of the table in Known Issue #14 (LL +1,013; with neutral as the
    reference, drop `sentiment_neutral`). Built from the capped `sentiment`; the ±3 cap never
    crosses zero, so `sentiment_raw` gives the identical split (verified in the step's log).
    Nothing is replaced — `sentiment`, `sentiment_raw`, `sentiment_type` and
    `sentiment_type_turn` all stay.
13. **First-message session covariates (`first_msg_*`, `session_age`, `session_arrival_rank`)**
    — added 2026-10-13. Every alternative's **session** described at its **first customer
    message** (the session's first type-1 in the Stage 1 stream, ordered `end_time, event_id`
    as in #5). Constant per session but different across the sessions of a set, so — unlike
    the `T`-based clock of #8 — they **are usable as main effects**. No look-ahead: every
    alternative has a customer turn before `T`, so the first message precedes `T`.
    - `first_msg_number_words` (capped at `--words-cap`, raw in `first_msg_number_words_raw`;
      median 14, 2,083 rows capped), `first_msg_number_chars`, `first_msg_number_lines`,
      `first_msg_duration` (typing time — **0 on 84.9% of sessions**, i.e. mostly unrecorded;
      weak covariate).
    - `first_msg_sentiment` (clipped to `±--sentiment-cap` like the turn column, raw in
      `first_msg_sentiment_raw`; 9,624 rows clipped), `first_msg_sentiment_type` (provider code,
      = sign, verified) and dummies `first_msg_sentiment_positive/negative/neutral` (enter two).
      Distribution differs a lot from turn sentiment: 13.7% negative, 3.2% positive, 83.1%
      neutral — opening messages are mostly neutral problem statements.
    - `first_msg_hour`, `first_msg_day_band`, `first_msg_is_night`, `first_msg_dow` — same
      definitions as #8 (shared helper `clock_columns`), on `first_msg_time`.
    - `first_msg_time` = the first message's `end_time`, i.e. the **agent-visible moment**
      (Stage 1's type-7 fix moved it to the queue exit; median gap to `queue_exit_time` = 0 s),
      the same clock as `waiting_time` and Stage 2's lower bound. `first_msg_event_id` links back.
    - `session_age = T − first_msg_time` (median 970 s, p90 4,210 s). `session_age >=
      waiting_time` on every row (verified). Correlated with `waiting_time` and
      `n_prior_agent_replies` by construction — check collinearity before entering together.
    - `session_arrival_rank` — dense rank of `first_msg_time` within the set (1 = the session
      that reached the agent first): FCFS by **session** arrival, whereas `fcfs_rank` ranks the
      **pending turns**. Chosen row is rank 1 in 55.4% of sets (chance ≈ 47.4%; turn-FCFS
      compliance is 51.1%); only 51.6% of rank-1 rows are also `FCFS = 1`.
    - **The metadata `first_sent` is not used**: it equals the first message's sentiment on only
      54% of sessions, so its definition is unclear.
14. **Session metadata known at assignment (`session_*`)** — added 2026-10-13, from
    `merged_session.csv` (`--sessions`), `outcome == 4` dropped as in Stage 2. Joined on
    (`id_session`, **the choice set's agent** from Stage 2's exploded `id_rep`), so a transferred
    session takes the subsession of the agent making this choice (all 1,372,356 rows matched on
    the pair; the first-subsession fallback was never needed). Hence these are constant per
    (session, agent), not per session: 132 transferred sessions carry different values in
    different agents' sets — intended.
    - `session_queue_time` — pre-assignment queue wait (median 24 s, p90 1,276 s).
    - `session_first_conv` (provider code) / `session_is_first_conv` (0/1) — code 1 = the
      visitor's first conversation: 99.8% of code-1 sessions have no earlier session of the same
      `id_visitor` (verified on `merged_session.csv`). 42.0% of sessions.
    - `session_origin` (1/2/3: 58.2% / 41.7% / 0.2%) and `session_engagement_skill` (98.8% = 1)
      — **codes undocumented**; ask the provider before interpreting.
    - `session_id_initiator` (raw) / `session_initiator_type`: 0 = initiator id `1` (32.9%),
      1 = this agent (51.1%), 2 = another agent (16.0%). **Meaning unconfirmed** — initiator 1
      sessions are silent abandonment twice as often, so it may mark who opened the chat.
    - `session_workload_at_assignment` — other sessions this agent had open when this session
      was assigned: Stage 2's mask `queue_exit' < t <= chat_end'` at `t` = this session's
      `queue_exit_time` (mean 4.30 vs `workload` at `T` 6.03). Brute-force verified on 300 rows.
    - **Deliberately left out (look-ahead):** `outcome`, `transfer_agent`, `answer_nps`,
      `answer_csat`, `chat_sentiment`, `score`, `average/min/max/last_sent`, `n_sent*`,
      `total_*` / `visitor_*` / `agent_*` totals, `inner_wait`, `other_time`, `closer_time`,
      `is_interactive`.

    Steps 13–14 add 27 columns: `df_reg_ready_13_10_2026.csv` has **86 columns**; the 59
    columns of `df_reg_ready_03_10_2026.csv` are byte-identical (verified), same 1,372,356 rows.

**Which columns can be main effects.** clogit conditions on the stratum, so anything constant
within a choice set drops out of the likelihood. Alternative-varying (usable): `FCFS`,
`fcfs_rank`, `stickiness`, `stickiness_streak`, `n_prior_agent_replies`,
`time_since_agent_last_replied`, `session_progress_left_customers`, `session_progress_total_customers`,
`session_progress_pct_customers`, `session_progress_left_all_msg`, `session_progress_total_all_msg`, `session_progress_pct_all_msg`,
`sentiment_type_turn` (categorical — enter as dummies, neutral = 3 as reference), and its
ready-made dummy form `sentiment_positive` / `sentiment_negative` / `sentiment_neutral` (enter
**two of the three** — the third is the reference). Also every per-session covariate of
#13–#14: `first_msg_number_words/chars/lines/duration`, `first_msg_sentiment` (+ type / two of
the three dummies), `first_msg_hour/day_band/is_night/dow`, `session_age`,
`session_arrival_rank`, `session_queue_time`, `session_is_first_conv`, `session_origin`,
`session_engagement_skill`, `session_initiator_type`, `session_workload_at_assignment`.
Set-level — interactions or sample splits **only**: `set_size`,
`prev_reply_gap`, `shift_id`, `time_in_shift`, `hour`, `day_band`, `is_night`, `dow`, and the
pre-existing `workload`, `flag`, `chosen_time`, `id_rep`. Note `corr(workload, set_size) = 0.057` — open sessions and *waiting* sessions are nearly unrelated, so `workload` is not a
competition measure; `set_size` is.

Runtime under a minute on the full table (dominated by loading the event stream and writing the CSV). Verified
row-by-row against the event stream on sampled sets (stickiness lag, FCFS pick,
session_progress_left_customers index arithmetic, multi-message turns, `n_prior_agent_replies`,
`time_since_agent_last_replied`, `session_progress_left_all_msg`/`session_progress_pct_all_msg`), and the
turn-wise word cap on the whole file (max 200; exactly the 1,627 rows with a raw total above
200 changed, each to 200).

## Stage 5 — Performance tables (prioritization counts, throughput, 1/LOS)

`src/stage_5_performance_tables.py`, added 2026-12-19. For the "does the way agents prioritize
make the system better managed?" hypotheses (note of 8 May 2026, `docs/Note_May_8_2026.pdf`
pp. 1, 3): prioritization measures next to performance measures. Whole-conversation /
whole-agent quantities built from the choices themselves, so **not clogit covariates**
(look-ahead and circular) — written to their own tables, not joined onto Stage 4.
**Full column reference (for the research team): `docs/stage_5_variables.md`** — keep it in
sync when a Stage 5 column changes. Stage 4 itself was not changed. Overlap with Stage 4
(verified on `df_reg_ready_13_10_2026.csv`): `n_customer_msgs` = `session_progress_total_customers`
and `n_customer_msgs + n_agent_replies` = `session_progress_total_all_msg` on every row;
`queue_time` ≈ `session_queue_time` (differs only on 287 transferred sessions: first vs. the
choosing agent's subsession); `session_start` ≈ `first_msg_time` (differs only on 1,007
agent-opened sessions: first event vs. first customer message).

```
python src/stage_5_performance_tables.py                      # newest df_choicesets_*.csv
python src/stage_5_performance_tables.py --choicesets df_choicesets_17_08_2026.csv
```

Runtime ~20 s. Writes `df_session_prio_<date>.csv` (one row per session, 316,169 × 27) and
`df_agent_perf_<date>.csv` (one row per agent, 932 × 23). Numbers below are from
`df_choicesets_17_08_2026.csv` → `*_19_12_2026.csv`.

**The four prioritization counts** — per (session, agent), summed to session and agent:

| # | Column | Definition | Total |
|---|---|---|---|
| 1 | `n_chosen_competing` | Stage 3 chosen row, set size > 1 | 646,734 |
| 2 | `n_chosen_alone` | Stage 3 chosen row in a one-alternative set (1,224,002) **+** agent replies Stage 2 never made a choice moment (agent had ≤ 1 session open) that answered a waiting turn (39,525) or are a `flag=1` re-engagement with an earlier customer message (2,964, Option-3 analogue) | 1,266,491 |
| 3 | `n_ignored` | Stage 3 chosen=0 row, outside the last lag | 727,526 |
| 4 | `n_ignored_last_lag` | Stage 3 chosen=0 row, inside the last lag | 26,309 |

Plus `r_<count>` = count / `n_choice_events` (sum of the four; sums to 1, so enter at most
three), and the note's headline ratios `chosen_vs_ignored` = (1)/((1)+(3)) and
`chosen_vs_ignored_incl_alone` = ((1)+(2))/((1)+(2)+(3)), both without the last lag. 869
replies outside Stage 2 answered nothing (proactive openers) and are not counted.

Decisions (agreed 2026-12-19):
- **"Ignored" only while the customer was waiting** = Stage 3 rows. The Stage 2
  concurrency lists hold 9.86M not-chosen appearances, of which 58% are after the session's
  last event (the ~20 min before `chat_end`), 34% mid-session with nothing pending, and only
  7.6% (= the 753,835 Stage 3 ignores) a genuinely waiting customer. The note's example (100
  last-lag ignores vs 20 others) looks like it was counted on the lists.
- **Last lag = the customer's final turn that is never answered**: no agent reply to the
  session at or after `T` (any agent). 3.5% of ignores, 7,153 sessions. The broader
  alternative "the final customer turn, answered or not" would be 28.1% and would discard
  real decisions (final questions the agent did answer).
- **Stage 3 table, not Stage 4's** — Stage 4 drops one-alternative sets (count 2) and the
  waiting-time outliers (the longest ignores).

**Customer wait (measure (a))** — `wait_mean / wait_sd / wait_max / n_answered_turns` over
every reply that answered a pending turn (choice moment or not), with Stage 3's exact
pending-turn rule. Per answered turn: median 58 s, p90 300 s. Never-answered last-lag turns
are not in it.

**Agent performance** — served = at least one reply by the agent; `id_rep = 1` excluded.
- `agent_throughput` = `agent_n_sessions / agent_active_hours`: each served session counted
  once; active hour = calendar hour (`end_time // 3600`) with ≥ 1 reply. Median 2.78/h.
  `agent_throughput_touched` is the literal "group by agent and hour" version (unique sessions
  replied to per active hour, averaged): a session spanning k hours counts k times, so it
  credits slow agents (median 4.44; corr 0.87 with the main one).
- `agent_mean_los` / `agent_median_los`: LOS per (session, agent) = last − first event
  carrying this agent's id (Stage 1 propagates the id onto the subsession's customer messages,
  so transfers split). First event = agent-visible moment (type-7 fix). **Not**
  `chat_end_time` (timeout stamp ~20 min late). `agent_inv_los = 3600 / agent_mean_los`
  (1/mean, not mean of 1/LOS): median 1.33 sessions/h. LOS is long-tailed (session median
  25 min, mean 49 min, p90 2 h) — use the median for a robustness check.
- `corr(agent_throughput, agent_inv_los) = −0.05`: agents who finish each customer faster do
  not serve more per hour, i.e. they run fewer conversations in parallel (Little's law:
  throughput ≈ concurrency × 1/LOS; implied concurrency median 2.0, corr 0.53 with the
  agent's mean `workload`).
- 103 agents served < 50 sessions — noisy; filter on `agent_n_sessions`.

**Session outcome fields** (from `merged_session.csv`): `outcome` and `answer_csat` /
`chat_sentiment` of the final subsession, `queue_time` of the first. `answer_csat` is 0 on 94%
of sessions — presumably no survey answer, treat 0 as missing. `answer_nps` and `score` are 0
on every row and are not carried. `id_session` is unique in this data (no session spans more
than a day, despite the docs' warning), so per-session grouping is safe.

**Verified:** the pending-turn rule reproduces Stage 3's `n_messages` and `waiting_time` on
all 1,630,865 normal chosen rows (the script checks this every run); 300 random sessions
(counts, ratios, waits) and 25 random agents (all six performance columns) re-derived by
brute-force loops — 0 mismatches; agent count totals equal session totals except the 42
`id_rep = 1` replies.

## Checker — `official_checker_18_04.py`

Rewritten to match the current pipeline. Run from the repo root:

```
python validation/official_checker_18_04.py                 # structural + Stage 2 cross-check + segmented sample
python validation/official_checker_18_04.py --sample 300     # + 300 random sets
python validation/official_checker_18_04.py --choice-sets 3996,756
python validation/official_checker_18_04.py --structural-only
```

**Reference data (the key change).** The checker now reads the **Stage 1 output** (`df_1_not_merged_2_merged.csv`) as the event stream, not a pre-pipeline raw file — that is what Stage 3 was actually built from, so the false mismatches of Known Issue #5 are gone. It also reads the **Stage 2 exploded table** (`df_exploded_all_data.csv`) for the **choice moment `T`** and the concurrency lists. Since Option 3 now measures to `T` as well, `chosen_time == T` on every row and the `max(chosen_time)` fallback is exact (though self-referential — it can no longer *catch* a wrong `chosen_time`); the exploded table is still required for the concurrency lists, which have no other source. Choice-set input defaults to the **newest** `df_choicesets_*.csv`.

Four validators:

- **`structural_report`** — whole file, vectorized, no event lookups: one-chosen-per-set, no duplicate alternatives, `waiting_time == chosen_time − end_time`, sign/range sanity, per-set constancy of `workload`/`flag`/`chosen_time` (no flag exception any more), `set size <= workload`.
- **`exploded_report`** — whole file, against Stage 2: every emitted alternative was in the agent's concurrency list, `workload == len(concurrent_sessions)`, `chosen_time == T` on every row.
- **`validate_n_messages`** — sampled sets, event level: rebuilds each alternative's pending turn with Stage 3's exact rules (the `>=` same-second tie rule *and* the Option-3 reconstruction) and verifies `n_messages`, first-pending `end_time`, `waiting_time`, `chosen_time`, the summed covariates (`COLS_TO_SUM`), and that the turn was genuinely unanswered.
- **`checker`** — sampled sets, set level: exactly one chosen; the chosen session is the only alternative with a reply at `T`; emitted alternatives match the concurrency list, with every dropped alternative justified by Stage 3's "no pending visitor turn" skip rule.

**Report format.** The whole-file passes mark `[OK]`/`[FAIL]` for invariants and `[INFO]` for expected categories (`no_chosen_set`, `singleton_set`, `id_rep_*`). The sampled passes print **one block per choice set listing every check as `[TRUE ]` / `[FALSE]` / `[ n-a ]`**, with both validators merged so a single block answers "which checks did this choice set pass?" — `n-a` means the check does not apply (Option-3 reconstruction on a normal set, or the Stage 2 coverage checks with `--no-exploded`). Each segment ends with a TRUE/FALSE/n-a tally per check, and the run ends with a failure summary and a verdict line. `--compact` collapses each set to one line plus its FALSE list.

Segmented sampling via `choose_choicets` / `segment_choice`, now seeded (`--seed`) and safe when a segment has fewer sets than requested. Nine segments — high/low `waiting_time`/`n_messages`/`workload`, plus `high_events`, `flag_reengagement`, `no_chosen` — at `--n-per-segment` each (default 5, so ~45 sets); `--sample N` adds N uniformly random sets on top.

**Colleague's original 3 checks** — (1) chosen session == session replying at `chosen_time` is *kept* as `chosen_is_replier` (now resolved against the true `T`); (2) "no events after `chosen_time`" was **dropped as vacuous** (the window was already filtered to `<= chosen_time`, so it could never fail); (3) "set of choice-set sessions == raw sessions whose last event is type 1/7" was **replaced** — Stage 2 defines concurrency from the *session metadata* window (`queue_exit_time < T <= chat_end_time`), not from the event stream, so the event-stream reconstruction disagreed with the pipeline by construction. The concurrency list itself is now the reference.

**Validated against injected defects** (n_messages, waiting_time, aggregation sums, chosen flips, alien sessions, workload, first-message end_time, chosen_time, deleted chosen row) — all ten classes are caught.

**Current status on `df_choicesets_17_07_2026.csv`:** all whole-file invariants hold (1,872,830 sets); 322/322 sampled sets pass `validate_n_messages`; the only `checker` failures are the deliberately sampled `no_chosen` sets.

---

## Key Definitions

| Term             | Meaning                                                                                                            |
| ---------------- | ------------------------------------------------------------------------------------------------------------------ |
| Choice set       | All sessions waiting for one agent at the moment of an agent reply                                                 |
| Choice moment    | `end_time` of an agent reply (type=2)                                                                            |
| Pending turn     | Consecutive type=1 messages since the session's last type=2                                                        |
| `n_messages`   | Count of messages in the pending turn                                                                              |
| `waiting_time` | `T` − clock start: the **first** pending message normally, the **genuine reply** on an Option-3 row |
| `workload`     | concurrent session count (raw`len(concurrent_sessions)`)                                                         |
| `chosen`       | 1 for the replied-to session, 0 otherwise                                                                          |

**event_type:** 1=visitor msg, 2=agent reply, 7=leaves queue (agent first sees session), 8/9=parallel-chat overhead (dropped).
**outcome:** 1=served, 2=served+transferred, 3=silent abandonment, 4=known abandonment, 5=reject invite, 6=no survey.

---

## Known Open Issues / Decisions Pending

1. **Abandonment filter — DECIDED.** Stage 1 drops `outcome == 4` (known abandonment) and this is the settled approach — known abandonment is excluded from the choice model. (Background: investigation showed both silent (3) and known (4) abandonment sessions can contain full agent–visitor interactions; the notebook explored dropping only known_abandonment sessions with an agent reply, but the decision is to drop all `outcome == 4`.)
2. **`stage_1.py` `__name__` bug — FIXED.** The `if __name__` block was indented inside `main()`. De-indented to module level.
3. **Filename drift / manual chain — RESOLVED.** `src/run_pipeline.py` now auto-chains the stages, passing each stage's output as the next stage's input (`df_1_not_merged_2_merged.csv` etc.), so no manual renaming. (Stage 1's standalone default output name still differs; only matters if a stage is run by hand outside the orchestrator.)
4. **Stage 2 concurrency code — RE-ACTIVATED.** Concurrency is now computed from scratch in `stage_2_concurrencies_and_explode.py` (numpy-optimized, verified against the original). The old precomputed `aggregated_df_11_5.csv` is no longer used (it was stale anyway). Carries `flag`.
5. **Checker reference-data mismatch — RESOLVED.** The checker read raw `merged_session_events.csv`, but choice sets are built from Stage 1 *output* (type=7 fix, updated end_times, merged type-2, propagated id_rep), so every session Stage 1 transformed produced a false mismatch. `official_checker_18_04.py` now reads `df_1_not_merged_2_merged.csv` (Stage 1 output) plus `df_exploded_all_data.csv` (Stage 2). Consequence: the checker validates **Stage 2 + Stage 3**; Stage 1's own transformations are out of its scope.
6. **Concurrency bounds — RESOLVED (lower bound → `queue_exit_time`/assignment; upper bound → `<=`).** The mask is `(queue_exit_time < T) & (chat_end_time >= T)` for choice moment `T`. Deep investigation of what these metadata fields are and which bound (if any) wrongly excludes waiting sessions:

   - **What the fields are (proved empirically):** `chat_start_time` **is** the session's **first-message `start_time`** (84.8% exact; diff = 0 at 25/50/75 pct) — i.e. when the customer *sent*, not "agent assigned" as the docs claim. `queue_exit_time` = `chat_start_time + queue_time` (arithmetic identity, ±1 s) = the **assignment / agent-visible** moment. `chat_end_time` is **NOT** the last-message end — only 0.1% match; it's a **late session-close/timeout stamp**, median ~**1,192 s (20 min)** *after* the last event (99.8% > last activity) — a generous marker.
   - **Lower bound — switched to assignment time `queue_exit_time` (advisor decision).** The pre-assignment queue wait (`chat_start → queue_exit`) is irrelevant to the agent's choices: the session wasn't on their plate yet. This aligns Stage 2 with Stage 1's type=7 fix (which already measures `waiting_time` from the agent-visible moment). **Verified safe: 0 new no-chosen sets** across 1,912,783 chosen sessions (an agent is never assigned a session *after* replying, so `queue_exit < reply` always holds for the chosen one). Effect on `workload`: mean **6.60 → 6.25** (~5% lower; median 6, p90 10 unchanged) — a genuine covariate shift, so results are **not** comparable across this change. **`outcome==4` (known-abandonment) sessions are dropped from the pool first** (customer gave up in queue, never assigned; bijection with `queue_exit_time==0`), which both matches Stage 1 and removes every 0-sentinel so no fallback is needed. *(Prior analysis of keeping `chat_start` as a strict `<` lower bound — the 375 early-message sessions, 152 excluded pending alternatives, the 696 proactive openers — is superseded by this switch but was the evidence that the lower bound wasn't wrongly excluding *served* customers.)*
   - **Upper bound — loosen to `<=` (same-second only).** `chat_end_time` is whole-second; a reply can land on the exact second of the metadata close while the visitor turn is open. Strict `>` dropped **53** genuinely closed-but-active *chosen* sessions (+~228 good-set alternatives; **281** total). `ends > reply` → `ends >= reply` recovers them (reply coincides with close = agent actively answering).
   - **The "35k dropped waiting alternatives" scare — a mirage, no further change.** Because `chat_end` is a *late* stamp, ~**35,167** sessions have a pending `type=1` at some same-agent reply `T ≥ chat_end` (within 1 h). Classified: **47%** served + short single trailing message (courtesy/closing, e.g. "thanks"), **12.4%** abandonment (`outcome=3`, customer already left), **40.6%** served + substantive trailing message. All occur *after* an already-generous close, so the customer is almost certainly gone — none are clear live waiting customers. The strict-ish upper bound (with the `<=` same-second fix) is therefore correct; **do not** switch to event-stream-based concurrency to "recover" them.
   - **Net change to Stage 2:** lower bound → `queue_exit_time` + drop `outcome==4`; upper bound `<=`. **Takes effect on the next Stage 2 re-run.**
7. **Same-second tie — two separate problems.** When a visitor (type=1) and an agent reply (type=2) share the exact same whole-second `end_time`, two distinct issues arise:

   - **Problem 1 — Stage 3 ignored Stage 1's sort order — FIXED (`>` → `>=`).** Stage 1 sorts ties by `event_type desc` (so a same-second visitor message sorts *after* the reply = pending), but Stage 3 used a strict `end_time > last_reply`, which drops the tied message — so the sort's decision never reached the result (e.g. choice_set 3996 became a spurious no-chosen set). Changed to `end_time >= last_reply` in `stage_3` (main path + Option 3 turn lower bound) and in the checker's `validate_n_messages`. (`>=` is exactly equivalent to "type=1 positioned after the last type=2" given the canonical sort — a simpler way to honor the same ordering; chosen over an explicit position-based form per advisor preference.) Verified: 3996 now yields `chosen=1` (`100071283`, `n_messages=1`, `waiting_time=28`); 756 stays no-chosen (true opener); flag=1 sets unchanged; checker validates all three True. **Takes effect only on the next full re-run** (current `df_choicesets_23_06_2026.csv` still reflects the old `>` behaviour).
   - **Problem 2 — the tie-break *ordering* is wrong ~60% of the time — OPEN.** The `event_type desc` rule *assumes* the agent reply preceded the visitor message on a tie. Full-data check: at the **12,003** tie points (0.40% of all agent replies), `start_time` **and** raw file order agree the **visitor message actually came first in ~60%** of cases. The correct fix is to break `end_time` ties by **true chronology** (`start_time` / file order) instead of `event_type`, in **Stage 1's canonical sort** — which also drives agent-message merging (3996's two replies would then merge into one well-formed choice moment). Cross-stage change, deferred pending advisor consultation. NOTE: with Problem 1 fixed but Problem 2 open, Stage 3 now faithfully reproduces a tie-break that is itself backwards ~60% of the time — i.e. **consistent, not yet correct**. The checker's `validate_n_messages` was aligned to the same `>=` rule, so it agrees with Stage 3 on tie cases.
8. **No-chosen choice sets — full breakdown.** After the `>=` tie fix (#7), the current table (`df_choicesets_28_06_2026.csv`) has **2,260** visible no-chosen sets (down from ~3,197 before the fix). Full trace of all 2,260 — every one is the agent acting with **no waiting customer turn to choose**, except one real gap:

   - **696 — proactive opener, reply == chat_start** (chosen session excluded from its own concurrent list at Stage 2; the reply *is* the session's first event). Genuine; not resolvable by a lower-bound tweak (verified 0 flip).
   - **1,181 — proactive opener, no events at all before the choice moment** (chosen alt present in exploded, skipped at Stage 3 for no pending type=1). Genuine.
   - **316 — `flag=1` re-engagement with no type=1 ever in the session** (Option 3 cannot reconstruct a turn without a visitor message). Genuine edge.
   - **6 — reply ≥ chat_end but no pending turn** (opener/already-answered). Genuine.
   - **61 — "closed-but-active" (the only real defect):** chosen session had a pending visitor turn but was excluded because the reply landed at/after `chat_end`. **53 fixed** by the Stage 2 upper-bound `<=` change (#6); **8** are hours-late replies left open.
   - So **2,199 of 2,260 are correct behavior** (proactive openers / re-engagements — open *policy* question whether Stage 2 should emit a choice set at all for an agent reply that answers no waiting customer), and only the 61 were a coverage bug (53 now addressed).
9. **Singleton choice sets — 65.4% of the output — OPEN (policy).** Surfaced by the rewritten checker's structural pass on `df_choicesets_17_07_2026.csv`: **1,225,607 of 1,872,830** sets contain exactly **one** alternative (mean alternatives/set = **1.40**). Not a bug — Stage 2 only emits choice moments with >1 concurrent session, and Stage 3 then skips every alternative with no pending visitor turn, so these are sets where all competitors had already been answered. But a one-alternative set contributes **zero information to a conditional logit** (its likelihood contribution is identically 1). Decide whether to drop them before estimation and, more importantly, whether they indicate the concurrency window is too generous (a session counts as "competing" from assignment to `chat_end` even while it has nothing pending). Related to the open policy question in #8.
10. **Unresolved `id_rep = 1` placeholder — 3,567 sets (0.2%) — OPEN (minor).** Stage 1's `rep_fix` propagates the first real `id_rep` back over the pre-assignment placeholder `1` per `(id_session, subsession)`; when a subsession contains **no** real agent id at all, the placeholder survives into the choice-set table. This is most of the 4,169 sets where `id_rep` varies *within* a set (the rest are transferred sessions, which appear in `merged_session.csv` under more than one agent). Harmless for estimation as long as `id_rep` is not used as a fixed effect on the choice-set table — Stage 2's concurrency uses the *session metadata* `id_rep`, not the event row's — but worth a fallback in `rep_fix` (e.g. propagate across subsessions) if agent-level covariates are ever added.
11. **`flag = 1` sets mechanically determine both new covariates — OPEN (decide before estimating).** On the Stage 4 table, `flag = 1` sets are **12.9%** of all sets, and on them:

    - **`stickiness` on the chosen row is 0 by construction.** `flag = 1` *means* the agent's previous type-2 was to a different session (that is the definition in `agent_unification.py`), so the re-engaged session can never be the sticky alternative. Measured: **0.0%** stay rate on `flag = 1` sets vs **41.2%** on `flag = 0`.
    - **`FCFS` on the chosen row is near-deterministic: 90.5%** (vs **45.2%** on `flag = 0`). A re-engaged session has usually sat untouched longer than the competitors' pending messages have waited, so the Option-3 clock makes it the longest-waiting alternative almost every time. (Not an artifact of the `waiting_time` basis — the `end_time` basis gives 93.7% on the same sets.)

    Pooled, these sets push the `FCFS` coefficient up and the `stickiness` coefficient down for reasons that are definitional, not behavioural. Either estimate on `flag == 0` and report `flag == 1` separately, or interact both covariates with `flag`.
12. **End of sessions ("last leg") — OPEN (decide).** Decide how to treat each session's final
    messages, which may reflect different behaviour (closing courtesies, wrap-up). Two options
    under discussion: (a) build an **additional** version of the choice-set table with a fixed
    number of last messages removed from every session, or (b) cut each session where a
    **behavioural change is identified**. Related facts: 23.5% of Stage 4 rows are the
    session's last customer turn (`session_progress_left_customers == 0`), and positive
    single-message turns are disproportionately last turns (see #14).
13. **Stickiness — needs a new variable, built in Stage 3 — OPEN.** Current `stickiness`
    (Stage 4 #4) no longer measures what we want because after the merge a row represents a
    **turn**, not a message. Plan: create a new stickiness variable in **Stage 3, before the
    turn aggregation**. To pin down first: current stickiness is computed from the Stage 1 event
    stream (agent's previous reply), where the relevant merge is Stage 1's **agent-message
    unification** (consecutive agent messages to one session become one reply, so "the agent
    stayed" always requires a visitor turn in between); Stage 3's turn aggregation merges
    *customer* messages. Decide which merge the new variable must precede.
14. **Sentiment coding for the main model — OPEN (agree with advisor).** Exploratory clogit on
    the Stage 4 table (552,753 `flag == 0` sets with one chosen row; controls
    `log1p(waiting_time)`, `FCFS`, `stickiness`, `n_messages`, `log1p(number_words)` — the
    per-message-capped version at the time; own numpy/scipy fitter, statsmodels is not
    installed). Log-likelihood gain over no sentiment:

    | Coding | LL gain | Coefficient(s) |
    |---|---|---|
    | raw linear | +84 | +0.028 |
    | cap above only (+3) | +88 | +0.030 |
    | cap ±3 / ±5 | +57 / +75 | +0.027 / +0.028 |
    | per-message cap ±3, re-summed | +66 | +0.028 |
    | mean per message | +15 | +0.016 |
    | dummies neg / pos (= `sentiment_type_turn`) | +1,013 | −0.29 / −0.15 |
    | bins ≤−3, −2, −1, +1, +2, ≥+3 (ref 0) | +1,195 | −0.53, −0.28, −0.25, −0.18, −0.08, −0.02 (n.s.) |

    Same pattern on all sets (incl. `flag = 1`). Readings: capping is irrelevant for the fit;
    the problem is functional form — both signs are chosen *less* than neutral, the negative
    effect grows with intensity (odds ratio ≈ 0.75 for any negative, ≈ 0.59 at ≤ −3; FCFS ≈
    1.41, stickiness ≈ 1.54 for scale). LL gains are fit, not effect size — the sentiment
    effect is sizeable where present but only ~29% of rows are non-zero and 48% of sets vary
    in sentiment. Post-hoc (label as exploratory): single-message +1 turns have median 3 words
    and are the session's last customer turn 35% of the time vs 21% for neutral —
    consistent with closing "thanks".
    **Suggested procedure (discussed, to avoid a specification search / p-hacking):** choose
    the main coding on a-priori grounds — the provider's own positive/negative/neutral
    categories via `sentiment_type_turn`, neutral as reference; show the 6-bin version as a
    functional-form robustness check; if a cap is ever used, justify it by the distribution
    (±3 ≈ 1st/99th percentile of row sentiment, 0.96% of rows), not by fit; report every
    coding tried in an appendix; optional stability check on a split by time or by agent
    (not random rows — the full data has already been looked at); **cluster standard errors
    by `id_rep`** in every model (choices by the same agent are not independent, so plain
    clogit SEs are too small). Write the decision down here before the main estimation.
    **Decided (2026-10-03) — the cap only:** Stage 4 now winsorizes `sentiment` to **±3**
    (step 10 above; raw kept as `sentiment_raw`), justified by the distribution — ±3 is exactly
    the 1st/99th percentile, 0.965% of rows — and **not** by fit, since the table above shows
    capping is near-irrelevant to the fit. This settles the *range* of the column, **not** its
    **coding**: linear vs. `sentiment_type_turn` dummies vs. the 6-bin version is still open
    with the advisor, and the capped column changes none of those numbers materially.

---

## Repo / Git Notes

- `.gitignore`: `*.csv`, `*.pdf`, `*.ipynb`, `*.log`, `big_code_*.txt`, `__pycache__/`, `*.pyc`, `.Rhistory` — data files, notebooks, logs, and cruft are **not** tracked. Pulling/cloning will not bring CSVs; copy data manually.
- `Choiceset_error_analysis.ipynb` was un-tracked via `git rm --cached` and is ignored on `main`. It lives in the **repo root** (not `notebooks/`) because it reads ~14 data CSVs by bare filename from the root.
- Remote: `origin` → `https://github.com/TamirS94/Service-system-research.git`.
- **Location:** moved on 2026-09-26 from `e:\github` to
  `E:\Users\Tamir\OneDrive - Technion\Service_Systems_Research` (repo, data and history came
  along; last commit before the move `ca05861`). The folder holds ~16 GB of `big_code_*.txt`
  logs plus ~6 GB of CSVs, which OneDrive will try to sync.
- Reference docs: `README.md` + `CLAUDE.md` (root), `docs/data_documentation.md`, `docs/stage_5_variables.md`, `validation/Algorithem_Checker.txt`.
