# Stage 5 variables — prioritization and performance tables

Column reference for the two tables written by `src/stage_5_performance_tables.py`. They
support the hypotheses on whether the way agents prioritize their customers makes the system
better or worse managed. Each table puts **prioritization measures** next to
**performance measures**.

| File | One row per | Rows (19_12_2026 run) |
|---|---|---|
| `df_session_prio_<date>.csv` | session (conversation) | 316,169 |
| `df_agent_perf_<date>.csv` | agent | 932 |

Produce them from the repo root after Stages 1–3:

```
python src/stage_5_performance_tables.py                      # newest df_choicesets_*.csv
python src/stage_5_performance_tables.py --choicesets df_choicesets_17_08_2026.csv
```

Inputs: the Stage 3 choice-set table, the Stage 1 event stream, the Stage 2 exploded table and
`merged_session.csv`. Numbers in this document are from `df_choicesets_17_08_2026.csv`.

> **Not covariates for the conditional logit.** Every variable here summarises a whole
> conversation or a whole agent, including what happened after any given choice moment, and the
> prioritization counts are built from the choices themselves. Joined onto the choice-set table
> they would be look-ahead and circular. Use them in session-level or agent-level analyses.

---

## Key terms

| Term | Meaning |
|---|---|
| Choice moment `T` | The time of an agent reply. At each reply the agent chose one waiting customer over the others. |
| Choice set | The conversations waiting for that agent at `T`, one Stage 3 row each. |
| Waiting | The customer has an **unanswered turn**: one or more customer messages sent since the session's last agent reply. |
| Last lag | The customer's **final turn that is never answered**: the customer wrote after the agent's last reply and no agent replied to the session again before it closed. Typically a closing "thanks". |
| Served | An agent served a session if they sent it at least one reply. |
| Active hour | A calendar hour (local wall clock) in which the agent sent at least one reply. |
| LOS | Length of stay: from the first to the last event of the session, measured separately for each agent who served it. |

All times are epoch seconds on the local wall clock. All durations are in seconds unless the
name says otherwise.

---

## The four prioritization counts

Every time a waiting conversation takes part in an agent's choice it gets exactly one of four
outcomes:

| # | Column | The conversation was… |
|---|---|---|
| 1 | `n_chosen_competing` | chosen, while at least one other conversation was also waiting |
| 2 | `n_chosen_alone` | chosen, while it was the only conversation waiting |
| 3 | `n_ignored` | waiting, and the agent replied to someone else (outside the last lag) |
| 4 | `n_ignored_last_lag` | the same, but during the last lag |

Each share is the count divided by the sum of all four (`n_choice_events`).

### Worked example

Customer X's conversation with one agent:

| Time | What happens | Counts for X |
|---|---|---|
| 10:00 | X writes. Y is also waiting. | |
| 10:01 | Agent replies to Y. | (3) ignored |
| 10:03 | Z writes. | |
| 10:04 | Agent replies to X; Z is still waiting. | (1) chosen with competition |
| 10:10 | X writes again; nobody else is waiting. | |
| 10:11 | Agent replies to X. | (2) chosen alone |
| 10:15 | X writes "thanks". | |
| 10:16, 10:20 | Agent replies to other customers; X is never answered again and the session times out. | (4) ignored in the last lag, twice |

So X has (1) = 1, (2) = 1, (3) = 1, (4) = 2 and `n_choice_events` = 5, giving shares
0.2 / 0.2 / 0.2 / 0.4. `chosen_vs_ignored` = 1 / (1 + 1) = 0.5 and
`chosen_vs_ignored_incl_alone` = 2 / 3. The answered waits are 4 min and 1 min, so `wait_mean`
= 150 s, `wait_max` = 240 s and `n_answered_turns` = 2. The final "thanks" was never answered,
so it has no wait.

### How each count is built

- **(1) and (3)–(4)** come from the Stage 3 choice-set table: a chosen row in a set with more
  than one row is (1); a not-chosen row is (3) or (4).
- **(2)** has two sources:
  - Stage 3 chosen rows in one-row sets (1,224,002): other sessions were open but none was
    waiting.
  - Agent replies that never became a choice moment because the agent had at most one session
    open (42,489). These count only if they answered a waiting turn, or if they are a
    re-engagement of a session that had an earlier customer message, the same rule Stage 3
    applies. The 869 replies where the agent wrote first and answered nothing are not counted.
- **Last lag:** a not-chosen row is in the last lag when no agent replied to that session at or
  after `T`.

| Count | Total | Share of all choice events |
|---|---|---|
| (1) `n_chosen_competing` | 646,734 | 24.2% |
| (2) `n_chosen_alone` | 1,266,491 | 47.5% |
| (3) `n_ignored` | 727,526 | 27.3% |
| (4) `n_ignored_last_lag` | 26,309 | 1.0% |

---

## Session table — `df_session_prio_<date>.csv`

| Column | Units | Definition |
|---|---|---|
| `id_session` | id | Session id. Unique in this data: no session spans more than a day. |
| `session_start` | epoch s | Time of the session's first event, which is the moment the agent could first see it. |
| `session_end` | epoch s | Time of the session's last event, from either side. |
| `session_los` | s | `session_end − session_start`, across all agents. Median 25 min, mean 49 min, p90 2 h. |
| `n_customer_msgs` | count | Customer messages in the session. |
| `n_agent_replies` | count | Agent replies. Consecutive agent messages to the same session with nothing in between are merged into one reply. |
| `n_agents` | count | Distinct agents who replied. More than 1 means the session was transferred. |
| `first_agent` | id | Agent of the session's first reply. In rare cases this is the system placeholder `1`. |
| `n_chosen_competing` | count | (1) Chosen while other conversations were waiting. |
| `n_chosen_alone` | count | (2) Chosen while it was the only one waiting. |
| `n_ignored` | count | (3) Waiting while the agent replied elsewhere, outside the last lag. |
| `n_ignored_last_lag` | count | (4) The same, during the last lag. |
| `n_choice_events` | count | (1) + (2) + (3) + (4). 0 on 6,571 sessions, which never had a waiting turn in a choice. |
| `r_chosen_competing` | share | (1) / `n_choice_events`. Empty when `n_choice_events` = 0. |
| `r_chosen_alone` | share | (2) / `n_choice_events`. |
| `r_ignored` | share | (3) / `n_choice_events`. |
| `r_ignored_last_lag` | share | (4) / `n_choice_events`. |
| `chosen_vs_ignored` | share | (1) / ((1) + (3)): how often the customer won when there was competition, last lag excluded. Empty when both counts are 0 (defined on 241,026 sessions). Mean 0.51. |
| `chosen_vs_ignored_incl_alone` | share | ((1) + (2)) / ((1) + (2) + (3)). The same, also counting uncontested choices. |
| `wait_mean` | s | Mean customer wait over the session's answered turns. A turn's wait runs from its first message to the agent reply that answered it. Median over sessions 99 s. |
| `wait_sd` | s | Standard deviation of those waits. Empty with fewer than two answered turns. |
| `wait_max` | s | Longest answered wait. |
| `n_answered_turns` | count | Customer turns that got a reply. |
| `outcome` | code | Session outcome of the final subsession: 1 served, 2 served and transferred, 3 silent abandonment. Known abandonment (4) is excluded from the pipeline. |
| `answer_csat` | 0–5 | Customer satisfaction survey answer, final subsession. **0 on 94% of sessions**, presumably no answer: treat 0 as missing. |
| `chat_sentiment` | −100…100 | Provider's session-level sentiment score, final subsession. The provider does not define it. |
| `queue_time` | s | Wait in the queue before the session was assigned, first subsession. |

The session-level counts add up every agent the session met, so a transferred session's
choices by both agents are included.

---

## Agent table — `df_agent_perf_<date>.csv`

The system placeholder `id_rep = 1` is excluded.

| Column | Units | Definition |
|---|---|---|
| `id_rep` | id | Agent id. |
| `agent_n_sessions` | count | Sessions the agent served. Median 358; 103 agents served fewer than 50. |
| `agent_active_hours` | hours | Calendar hours with at least one reply by the agent. Median 130. |
| `agent_throughput` | sessions / h | `agent_n_sessions / agent_active_hours`: sessions served per active hour, **each session counted once**. Median 2.78. |
| `agent_throughput_touched` | sessions / h | The literal "group by agent and hour" version: for each active hour, the number of distinct sessions the agent replied to, averaged over active hours. A session that spans several hours counts once in each, which gives slow agents extra credit. Median 4.44; correlation 0.87 with `agent_throughput`. |
| `agent_mean_los` | s | Mean LOS over the agent's served sessions. LOS = last minus first event of the session's events for this agent, so a transferred session is split between its agents. Median over agents 2,675 s (45 min). |
| `agent_median_los` | s | Median of the same LOS values. A robustness check, because LOS has a long right tail. |
| `agent_inv_los` | sessions / h | `3600 / agent_mean_los`: one over the **mean** LOS, not the mean of one over each LOS (that would blow up on very short sessions). Median 1.33. |
| `n_chosen_competing` … `n_ignored_last_lag` | count | The four counts for the choices this agent made, summed over all their sessions. |
| `n_choice_events` | count | Their sum. |
| `r_chosen_competing` … `r_ignored_last_lag` | share | The four shares from the **summed** counts (not an average of session shares), so long sessions are not outweighed by short ones. |
| `chosen_vs_ignored`, `chosen_vs_ignored_incl_alone` | share | As in the session table, from the summed counts. |
| `wait_mean`, `wait_sd`, `wait_max`, `n_answered_turns` | s / count | Customer wait over every turn this agent answered. |

---

## Overlap with Stage 4 columns

A few session-table columns repeat or resemble columns of Stage 4's regression-ready table
(`df_reg_ready_<date>.csv`). They are kept so the session table stands on its own. Compared on
`df_reg_ready_13_10_2026.csv` (1,372,356 rows):

| Stage 5 column | Stage 4 column | Relation |
|---|---|---|
| `n_customer_msgs` | `session_progress_total_customers` | **Identical** on every row. |
| `n_customer_msgs + n_agent_replies` | `session_progress_total_all_msg` | **Identical** on every row. |
| `queue_time` | `session_queue_time` | Equal on 99.86% of rows. The 1,943 differing rows (287 sessions) are all transferred sessions: Stage 4 takes the queue time of the subsession of the agent making the choice, Stage 5 that of the first subsession (the customer's original queue). |
| `session_start` | `first_msg_time` | Equal on 99.58% of rows. The 5,774 differing rows (1,007 sessions) are all sessions where the agent wrote first: Stage 4 uses the first **customer** message, Stage 5 the first event of either side. |
| `wait_mean`, `wait_max` | `waiting_time` | Different quantities. `waiting_time` is how long an alternative had waited **so far** at one choice moment. A Stage 5 wait is the **complete** wait of an answered turn, so on the chosen row of an ordinary choice set the two are equal (checked on all 1,630,865 such rows). |
| `session_los` | `session_age` | Different. `session_age` runs from the first customer message to the choice moment; `session_los` covers the whole session. |
| `n_agent_replies` | `n_prior_agent_replies` | Different. The Stage 4 column counts only replies before the choice moment. |
| `n_chosen_alone` | `set_size` | Related. One-row choice sets (`set_size` = 1) feed count (2), but Stage 4 removes them, so they appear only in Stage 5. |

Throughput, 1/LOS, the four counts and their shares exist only in Stage 5.

---

## Using the variables

- **The four shares sum to 1.** At most three can enter one regression, and the left-out one is
  the reference (as with the sentiment dummies).
- **Throughput and 1/LOS measure different things.** Across agents their correlation is −0.05:
  agents who finish each customer faster do not serve more customers per hour, because they run
  fewer conversations in parallel. Little's law ties the two together: throughput ≈ average
  concurrency × 1/LOS. The implied concurrency has median 2.0 and correlation 0.53 with the
  agent's mean `workload`.
- **Ignores scale with the agent's pace.** One ignore is recorded every time the agent replies to
  someone else while the customer waits. A fast agent therefore produces more ignores per minute
  of waiting than a slow one. The wait columns are the time-based complement.
- **Agent values are whole-period traits.** They include work after any given choice moment.
  Causality can run both ways: an agent's prioritization style can itself change their LOS and
  throughput.
- **Small agents are noisy.** Filter on `agent_n_sessions`, e.g. ≥ 50.
- **LOS is long-tailed.** Messaging is asynchronous and customers return after long gaps, so the
  mean LOS is driven by long sessions. Check results with `agent_median_los`.
- **`chat_end_time` is not used for LOS.** It is a timeout stamp about 20 minutes after the last
  activity, and using it would add roughly 20 minutes to every LOS.

---

## Definition choices and why

1. **"Ignored" is counted only while the customer was waiting.** A session stays on the agent's
   list of open conversations until its close stamp, waiting or not. Across those lists there
   are 9.86 million appearances where the session was not chosen:
   - 58% fall after the session's last event, in the roughly 20 minutes before the system closes
     it;
   - 34% are mid-conversation with nothing to answer, because the agent was waiting for the
     customer;
   - only 7.6% (753,835) are a customer actually waiting.

   Only the last group says anything about prioritization, and it is exactly the Stage 3 table.
2. **The last lag is the final turn that is never answered.** This covers 3.5% of ignores, in
   7,153 sessions. The broader reading, "the customer's final turn, answered or not", would cover
   28.1% of ignores and would throw away real decisions: final questions that the agent did
   eventually answer.
3. **The Stage 3 table is used, not Stage 4's.** Stage 4 removes one-row choice sets, which hold
   count (2), and waiting-time outliers, which are the longest ignores.
4. **Throughput counts each session once.** The per-hour version (`agent_throughput_touched`) is
   kept for comparison.

The four counts and the last-lag split come from the research note of 8 May 2026
(`docs/Note_May_8_2026.pdf`, p. 3). Throughput and 1/LOS as performance measures are from p. 1.

---

## Verification

- The script rebuilds the waiting turn of every agent reply with Stage 3's rule and checks it on
  each run. It matches Stage 3's `n_messages` and `waiting_time` on all 1,630,865 ordinary chosen
  rows.
- 300 random sessions (counts, shares, waits) and 25 random agents (all six performance columns)
  were recomputed independently with plain loops: no mismatches.
- The agent-table counts add up to the session-table counts, except for the 42 replies by the
  system placeholder, which the agent table excludes.
