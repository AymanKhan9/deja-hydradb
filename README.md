# Deja: learned tool loadouts for agents, on HydraDB

**Live demo: https://deja-hydradb.vercel.app** · [Article on X](https://x.com/AymanKhan90/status/2122198078967226712) · MIT licensed

![Deja](docs/img/1_cover.png)

Agents now sit in front of hundreds or thousands of MCP tools. Preloading them all burns the context window, and plain
tool search over descriptions misses the tools a task *actually* ends up calling, especially the second server a task
needs. **Deja remembers, in a HydraDB graph, what past tasks needed, and gets sharper with every task it serves.** That memory (similar past tasks vote for the tools that worked for them) is what beats tool search: +9.9 points over Claude Code's own tool search on whole tasks, at a thirteenth of the tokens. The rest of the graph (word and co-use hops, failed calls, quarantine, the live catalog) adds about a point to ranking; its job is keeping that memory correct and shared as tools fail and change.

## Install

The installable server is that votes-only memory, in a SQLite file on your machine. One command registers it with Claude Code:

```bash
uvx deja install
```

From a checkout of this repo, before the package is on PyPI:

```bash
uv run deja install
```

`deja install` writes `~/.deja/upstreams.json` when that file is missing (your servers, in the usual `mcpServers` format) and runs `claude mcp add`. `deja install --print` prints the command and an `mcp.json` fragment for any other MCP client. The server it registers is `deja serve`, with `DEJA_RAMP=20` and `DEJA_BUDGET=1000` (a catalog of about 60 tools; the benchmark's 400 and 2,000 were fit on Toucan's 2,236). Memory is `~/.deja/deja.sqlite`. It starts empty, and its weight ramps up over the first 20 tasks. `DEJA_HOME` moves the directory.

`uv run python product_check.py` is the end-to-end check: a scripted client, three fixture servers, no HydraDB.

## Results

**The served model learns only from tool calls that worked** (12–15% of recorded calls errored), abstains when nothing in
the catalog fits, ramps memory's weight up over its first 400 tasks (cold start), and reads the live tool catalog from the
graph. Each of those is measured below. First, the core comparison, which learns from and scores *every called tool*:

8,612 tasks run against real MCP servers (Toucan-1.5M: questions LLM-generated from each server's tools, tool calls
really executed) · 2,236 tools across 367 servers · 2,000-token budget.
Metric: share of tasks where **every** tool the agent called was already in its **first** loadout.

| Method | All tasks | Called tools on 2+ servers (31%) |
|---|---|---|
| Tool search: vector (bge-small) over tool descriptions | 37.4% | 19.0% |
| Tool search: BM25 keywords | 34.0% | 21.1% |
| Tool search: hybrid, reciprocal-rank fusion of vector + BM25 | 42.8% | 27.5% |
| **Tool search: Deja's base alone** (cosine + 0.15 · BM25) | 46.1% | 30.0% |
| Load whole servers, vector-ranked | 43.5% | 12.6% |
| Vector + learned popularity (non-graph learner) | 43.0–43.5% | 22.8–24.6% |
| **Deja, votes only** (same base; the 20 nearest past tasks to the task and to each of its steps vote for the tools they used; no graph hops) | 71.7–72.6% | 49.4–50.5% |
| Deja v1, first shipped: word + co-use edges, no task memory | 52.4–53.2% | 27.3–28.4% |
| **Deja**: hybrid base + task and step memory in HydraDB + co-use hop + word hop | 72.3–73.4% | 49.6–51.4% |
| Deja without word edges (ablation) | 72.1–73.1% | 49.0–50.5% |
| Deja without co-use edges (ablation) | 72.0–73.0% | 50.2–51.4% |
| *v4 for reference (before step recall and the length penalty)*: tool search / votes only / Deja | 43.6% / 68.1–68.7% / 70.4–70.9% | 27.2% / 42.2–43.4% / 45.4–45.8% |

**Held out, live from HydraDB:** on 200 tasks the served graph never learned from (all answerable), every tool that worked was in the first loadout for **81.4%** vs tool search 47.2%; loadouts carried a chronically broken tool 0.0% of the time vs 56.5% for tool search. The served policy answered with Deja on 198 and abstained on 2. Graph reads per loadout p50 115 ms / p95 201 ms. Every served decision and loadout is identical to the in-memory twin (`matches_oracle: True`).

**Read this table honestly.** Memory of past tasks does most of the work. Deja keeps it in HydraDB as
`(:Task)-[:USED]->(:Tool)`, and the 20 nearest past tasks vote for the tools they used. **Deja, votes only** is that
memory alone, a one-step lookup, and it gets most of the lift over tool search. The full model adds two multi-step graph
reads, a word hop and a co-use hop, worth 0.9 points overall and
0.7 on multi-server tasks (means over the 4 orderings; see the ablation rows for each hop). Our first shipped version (v1) had no task memory and lost to this baseline. A reviewer added the
baseline, we reproduced it, and we rebuilt around it. The v1 row stays in the table.

Evaluation is **prequential**: every task is scored *before* Deja learns from it, so the x-axis is literally "tasks
served". Ranges cover 4 orderings (dataset order and 3 shuffles). One row per Toucan `prompt_id`; only 36 of 8,612
question texts are exact duplicates, and 1.8% of tasks have an earlier task at cosine ≥ 0.95. Weights are not tuned per
ordering. Model choices were made on shuffle 1 only: K=20 neighbours; votes weighted by similarity⁸ (tried 1 and 8); the
base adds 0.15 · BM25 to cosine (tried 0.05, 0.15, 0.25, 0.35). Word weight 0.5 and co-use weight 0.2 are unchanged from
v1. **v5 (from a reviewer's analysis, reproduced here):** each step of a multi-step task ("…, then …", sentence ends) also
recalls its own 20 nearest past tasks, which vote the same way, and a tool keeps its best step vote (weight 0.5, tried
0.25–1.0); and every ranked method subtracts 0.05 · ln(tokens) so a long schema has to earn its space (tried 0.02–0.2).
We dropped a step-to-tool cosine term that added 0.3 points on shuffle 1, to keep it simple. **Cold-start ramp:** memory's
weights (task votes, step votes, both hops) scale with min(1, tasks learned / 400), for votes only too; 400 was best of
50–1,600 on shuffle 1 (it ties 800), and it lifts the first 100 tasks on every ordering without changing anything after 400. **Votes only
and tool search get the same changes** (step votes for votes only, the length penalty for both), so the graph's gain is
measured like for like; both changes lift votes only nearly as much as Deja, which is why the hops' margin is smaller
than in v4.

<function <lambda> at 0x7b21ec3b2a20>

**Where Deja still misses** (shuffle 1, 2,289 misses): 4% need more tools than fit in 2,000 tokens, 24% need a tool that no past task has used yet, and 73% had every tool in memory but ranked it too low. On the 10% of tasks that need a never-used tool, Deja gets 38.1% against 41.0% for its own base alone: memory can't help with a tool it has never seen. The stream numbers use an in-memory twin of exactly the served model; the twin is checked equal to
HydraDB reads on the held-out set and in `python hydra_store.py`, which also checks the per-task learning path: bulk-load
300 tasks, ingest 100 one at a time, and require identical loadouts on the next 100.

![results](docs/img/2_results.png)

**Learning curve** (shuffle 1, log-spaced buckets so the cold start is visible):

![learning curve](docs/img/3_learning_curve.png)

| tasks already served | 0–50 | 50–100 | 100–200 | 200–400 | 400–800 | 800–1,600 | 1,600–3,200 | 3,200–6,400 | 6,400–8,612 |
|---|---|---|---|---|---|---|---|---|---|
| Tool search (vector) | 34% | 30% | 38% | 38% | 41% | 36% | 37% | 38% | 38% |
| Tool search (Deja's base) | 48% | 42% | 52% | 44% | 50% | 46% | 45% | 46% | 47% |
| Deja, votes only | 52% | 40% | 58% | 55% | 62% | 65% | 71% | 75% | 78% |
| Deja v1 | 38% | 30% | 45% | 42% | 49% | 50% | 51% | 54% | 55% |
| Deja | 52% | 40% | 59% | 56% | 61% | 66% | 72% | 76% | 79% |

**Does the gap over tool search keep widening?** It widens, then flattens. Deja minus its own base used as tool search, shuffle 1: 100–200 tasks +7, 200–400 tasks +12, 400–800 tasks +11, 800–1.6k tasks +21, 1.6k–3.2k tasks +27, 3.2k–6.4k tasks +30, 6.4k–8.6k tasks +32. Deja is level with tool search over its first 100 tasks (46% vs 45%) and ahead from the 100–200 bucket on (v4 was ahead from 100–200; the ~400 figure in the launch article was v2). 73% of the remaining misses are tools memory already has but ranks too low, so ranking, not coverage, is the next ceiling. But "in memory" doesn't mean the neighbours found it: for 39% of those misses (served model, after 400 tasks) no similar past task or step voted for the tool at all, and the median missed tool sits at rank 40 when about 16 tools fit. A reader (@OctoHallHQ) suggested weighting each past task's votes by whether that task succeeded. Toucan has an LLM judge's completeness score (1–5) for every task, so `success_weight.py` tried it on the served model: 76.2% as served, 75.4% with votes × score/5, 74.6% dropping tasks scored ≤ 2, 75.8% dropping only 1s. Votes already come only from calls that worked; a likely reason is that a low score marks an answer that fell short, not wrong tools, so down-weighting those tasks discards good evidence.

**Does the lead need near-duplicates?** Toucan's questions recur by construction, so here is accuracy by how similar the
closest past task was (shuffle 1, tasks after the first 400). For scale: "List my open GitHub issues" and a past task
about trending GitHub repositories are 0.76 similar.

| Closest past task similarity | Tasks (shuffle 1) | Tool search | Votes only | Deja | Deja's lead over tool search |
|---|---|---|---|---|---|
| 0.00-0.70 | 60 | 30.0% | 50.0% | 50.0% | +20.0 |
| 0.70-0.80 | 1,548 | 35.5% | 58.3% | 59.2% | +23.7 |
| 0.80-0.90 | 4,767 | 43.8% | 72.8% | 73.8% | +30.0 |
| 0.90-0.95 | 1,685 | 60.7% | 88.7% | 89.0% | +28.3 |
| 0.95-1.00 | 152 | 72.4% | 94.1% | 94.7% | +22.4 |

**Other token budgets** (shuffle 1):

| token budget | 1,000 | 2,000 | 4,000 |
|---|---|---|---|
| Tool search (vector) | 26.5% | 37.4% | 48.2% |
| Tool search (Deja's base) | 32.0% | 46.1% | 59.3% |
| Deja, votes only | 56.4% | 72.6% | 82.2% |
| Deja | 57.1% | 73.4% | 83.2% |

### Learning only from calls that worked

`(:Task)-[:USED]->(:Tool)` used to record that a tool was *called*, so a call that errored still earned votes. Toucan
stores each executed call's response; a call counts as failed if its response opens with an error (HTTP 4xx/5xx,
missing API key, crash, "unknown tool"). Hand-check: 40/40 sampled flags were real failures, and 28/30 unflagged
responses were real successes (the two misses' patterns were then added). 21% of tasks contain a call that never
succeeded. The served model writes the outcome as the edge type, `USED` for successes and `FAILED` for failures, and
only successes vote or count. Mean of 3 shuffles; "chronically broken" = fails in ≥ 80% of the ≥ 10 tasks that call it:

| | Every tool that worked loaded | Every called tool loaded | Loadout has a chronically broken tool |
|---|---|---|---|
| Tool search (vector) | 40.0% | 37.4% | 35.0% |
| Tool search (Deja's base) | 49.0% | 46.1% | 50.1% |
| Deja votes only, learning from every call | 74.4% | 72.2% | 49.2% |
| Deja, learning from every call | 75.3% | 73.2% | 48.8% |
| Deja votes only, successes only | 75.0% | 67.8% | 28.6% |
| Deja, successes only | 76.0% | 68.4% | 26.3% |
| **Deja, successes only + quarantine (served)** | 75.7% | 64.3% | 8.9% |
| Deja, successes only + reliability penalty (dropped) | 69.5% | 56.8% | 5.8% |

On the tools that worked it is as good or slightly better, and loadouts carrying a broken tool drop by more than half.
The v5 length penalty packs more, shorter tools into the same budget (tool search: 18 tools per loadout instead of 14), so
every method without quarantine carries a broken tool more often than in v4 (tool search 35% → 50%); with quarantine Deja
goes from 7.2% to 8.5%.

**Quarantine (served).** The `FAILED` edges are read, too: a tool goes into quarantine when at least 4 of its last 5
recorded outcomes failed, stored as `(:Quarantine)-[:HOLDS]->(:Tool)` and kept in step by the learner. A held tool is
never scored, except for one task in every 200 where it gets a trial, so a tool that gets fixed can earn its way back
(two successes in its last five releases it). Two caveats: the "broken tool" measure counts tools that fail in most runs,
which is close to what the rule removes, so the drop is partly by construction; and the every-called-tool number falls
further, because quarantined tools that the agent still tried no longer appear.
It no longer loads tools whose calls failed, so the every-called-tool number falls; both are reported. The graph keeps
its lead over votes only built the same way.

### Knowing when nothing fits

Toucan has no "no suitable tool" tasks, so we built them. Cluster servers by tool embeddings (single-linkage at cosine
0.85), hold out whole clusters plus every server within 0.80 of them (3 seeds, about 37 servers each), and call a task
unanswerable only if all its servers were removed **and** no remaining tool resembles any tool it needed (tool-tool
cosine < 0.80; hand-checked substitutes score 0.83–0.93, non-substitutes 0.52–0.78). Without that substitute check,
about half the "unanswerable" weather tasks still had a working weather server left. Unanswerable tasks per seed:
431, 317, 368.

How well each signal separates answerable from unanswerable tasks (AUROC, 3 seeds, warm memory): closest past task 0.84–0.89, best tool match 0.66–0.78, top vote share 0.73–0.84, neighbour agreement 0.68–0.76, server spread 0.45–0.50, co-use coherence 0.55–0.59.
The abstain rule is a two-feature logistic regression (closest past task, best tool match) fit on seed 1 and tested on
seeds 2 and 3:

| Allowed wrong abstentions (fit on seed 1) | No-fit tasks caught (seed 2 / 3) | Answerable wrongly abstained (seed 2 / 3) | Same, with graph signals added: caught |
|---|---|---|---|
| 2% | 21% / 12% | 2% / 2% | 27% / 14% |
| 5% (served) | 46% / 31% | 5% / 5% | 48% / 31% |
| 10% | 67% / 49% | 11% / 11% | 69% / 49% |
| 20% | 83% / 71% | 22% / 21% | 84% / 67% |

**The graph doesn't help here.** Adding the graph signals (vote share, neighbour agreement, server spread, co-use
coherence) changed the catch rate by −2 to +2 points, so the served rule uses similarity only. **No cold-start
fallback any more:** v4/v5 switched to plain tool search when the closest past task was below 0.66. With memory's
weight ramping up over the first 400 tasks, the best switch point fit on seed 1 is 0.00, i.e. never switch, so the
fallback was removed.

**Remembering what couldn't be served.** The shipped rule forgets every task it abstained on, so the 50th request for a
missing capability looks as new as the first. Remembering each unserved task (a `Task` node with no `USED` edge) adds
two signals: how close the nearest unserved past task is, and the unserved share of the 20 nearest past tasks. We report
two views, because the benchmark's unserved tasks come from held-out servers and naturally repeat: "gap repeats" lets an
unserved task see earlier unserved tasks from its own servers; "new gaps only" doesn't, which is what the first request
for a new missing capability looks like. The combined rule abstains if either the shipped rule or the memory rule says so.

| Allowed wrong abstentions (fit on seed 1) | Shipped rule: caught | Unserved memory: caught, gap repeats | Unserved memory: caught, new gaps only | Combined rule: caught, repeats / new | Combined: wrongly abstained | Combined: caught among first 20 unserved |
|---|---|---|---|---|---|---|
| 2% | 21% / 12% | 86% / 88% | 41% / 26% | 81% / 86% ; 41% / 26% | 2% / 2% | 60% / 60% |
| 5% | 46% / 31% | 89% / 90% | 58% / 37% | 89% / 90% ; 60% / 37% | 4% / 5% | 80% / 75% |
| 10% | 67% / 49% | 92% / 92% | 72% / 50% | 93% / 93% ; 76% / 53% | 8% / 9% | 90% / 90% |

Most of the gain is the same missing capability being asked for again; there is a smaller real gain on new gaps. This
needs a signal that a task went unserved (the agent called nothing, or the user said so). The live demo has no such
signal, every Toucan task is answerable, so it ships in the evaluation and the model, not on the page.

### Tools come and go

The catalog is graph state: `(:Catalog)-[:LISTS]->(:Tool)`. When a server drops a tool from `tools/list`, Deja deletes
one edge and gives the `Catalog` node a new version; every read is filtered to the live catalog, whatever memory says.

**The removal test, on HydraDB:** learn a task that used tool A → remove A from the catalog → repeat the task. Over 40 cases, A was never loaded again (40/40) and the token budget was still packed (40/40).

**Removing 10% of tools mid-stream** (3 seeds, tasks still answerable afterwards): reading the live catalog keeps 79.4% success, against 78.0% when trusting stale memory, which also spends 143 tokens per loadout on tools that no longer exist. Tool search: 40.6%.

**When a removed tool has a near-twin that stays** (`subst_check.py`, 3 orderings, 10% of tools removed halfway, tasks after the removal that needed a removed tool with a live tool at cosine ≥ 0.80): Deja as served, which drops a removed tool's votes, loaded every needed tool or a substitute for 74.9–76.3%; passing the removed tool's votes to its closest live substitute (a `SUBSTITUTE` edge) gives 78.7–81.9%. Tool search: 44.1–44.7%. Votes only gains almost as much (73.2–75.3% → 77.3–80.5%), so Deja's lead over it with substitutes is +1.37 points (95% CI +0.75 to +2.00): a real gain for the served model, not a graph-only one. Not shipped yet.

**The same test through the server's loadout path** (`catalog_check.py`, the function behind `/api/loadout`): 20 tools removed while the server's catalog was warm were absent from both columns in 20/20 loadouts asked for right after the removal and 20/20 six seconds later; re-added, 20/20 came back. A reader (@webmcpx) spotted that the server cached the catalog for 5 s, so a removed tool could be served for up to 5 s after removal; this test failed on that version (14 of 20 still loaded the removed tool). Now every catalog write gives the `Catalog` node a new version, and the server re-reads the tool list whenever the version changes, whichever process made the change.

## How it works

![how it works](docs/img/4_how_it_works.png)

```
(:Task) -[:USED]-> (:Tool)                                   every past task and the tools that worked for it
(:Task) -[:FAILED]-> (:Tool)                                 calls that errored (recorded, never vote)
(:Catalog) -[:LISTS]-> (:Tool)                               the live tool catalog
(:Term {df}) -[:LED]-> (:Link {n}) -[:TO]-> (:Tool {uses})   a word in past tasks → the tool that solved them
(:Tool) -[:CO]-> (:CoLink {n}) -[:TO]-> (:Tool)              tools used together in one task
```

0. **Abstain:** a two-feature rule (closest past task, best tool match) decides first. If nothing fits, load nothing
   and say why; otherwise continue. (Cold start: memory's weights ramp up over the first 400 tasks learned.)
1. **Recall similar tasks:** embed the task (bge-small) and pick the 20 most similar past tasks by cosine (numpy, a plain
   vector index). Read their `USED` edges from HydraDB in one id-anchored batched read; each votes for its tools,
   weighted by similarity. `fused = base + 1.0 · votes`, where `base = cosine + 0.15 · BM25/max(BM25)` and each neighbour's vote is
   weighted by similarity⁸ (near neighbours dominate). **Steps** of a multi-step task do the same on their own (one more
   batched `USED` read for all steps); a tool keeps its best step vote.
2. **Co-use hop:** from the top 5 of the fused ranking, walk `CO` → `CoLink` → `Tool` to the tools those are
   usually used with (about +1 point overall).
3. **Word hop:** from the task's 8 rarest words (highest idf), walk `LED` → `Link` → `Tool`, weighted by learned counts.
   Limiting it to 8 words cut the rows read about 4× and slightly *raised* accuracy. This hop carries most of the
   multi-server gain (about +3 points).
4. **Rank and pack:** `fused + 0.5 · words + 0.2 · co-use + 0.5 · step votes − 0.05 · ln(tokens)`, packed greedily into the token budget.
5. **Learn:** after the task, write a `Task` node with `USED` (worked) and `FAILED` (errored) edges, and update the word
   and co-use counts from the calls that worked. All reads are filtered to the tools the `Catalog` node currently lists.

HydraDB specifics that shaped the design:
- Batch writes can set node properties but not edge properties, so counts live on reified `Link` and `CoLink` nodes.
- List parameters are rejected outside `UNWIND`, so multi-key reads use scalar parameters.
- The vote hop uses the id-only batched read shape, which skips per-row property reads.
- The served graph keeps word links seen ≥ 2 times, at most 10 per word.

## Under load

16 concurrent planners computing full loadouts (task-vote, step-vote, word and co-use reads) from one single-node HydraDB while a learner keeps writing new tasks: **0 errors**, 8.1 loadouts/s, p50 1996 ms, p95 2790 ms, 37 tasks learned meanwhile. A single planner gets 2.6/s at p50 385 ms, so 16 planners give 3.2× the throughput. Step recall costs throughput under contention: v4, without it, did 10.3 loadouts/s with 16 planners. The step votes share one graph read with the task votes; what remains is likely the extra per-step neighbour searches, which run in Python. Correct under contention; throughput is the ceiling of one node on one machine. HydraDB scales reads by adding
query nodes over the same object store, which we haven't done here.

## With an agent in the loop

Every number above is "the right tools were in the loadout". To check that this changes what an agent does, Claude Opus 5.5 (via OpenRouter, medium effort) got each of the 199 held-out tasks twice, once with Deja's live loadout and once with the hybrid tool search's, and we scored the **first tool it called** (`agent_check.py`).

| | Deja's loadout | Tool search's loadout |
|---|---|---|
| First call was a tool that worked in the recorded run | **63.3%** | 44.2% |
| First call matched the recorded agent's first working call | 55.3% | 38.2% |
| Model called no tool (said none fits) | 4.0% | 9.5% |
| Prompt tokens per request | 3,256 | 3,279 |

Paired: **+19.1 points (95% bootstrap CI +13.1 to +25.1)**; Deja's loadout was better on 41 tasks and worse on 3, at the same prompt size. 2 of 398 requests failed on the provider's credit limit and count as misses for both. One model, one run, first tool call only: it shows the loadout changes what the agent does, not end-to-end task success. This check ran on the v4 loadouts, before step recall and the length penalty; it hasn't been re-run on v5.

**Whole tasks in Claude Code** (`agent_bench.py`). Claude Code (`claude -p`, Opus 5.5, on a Claude Pro account) ran 192 held-out tasks to the end, three ways: with Deja's loadout, with the votes-only loadout, and with all 2,236 tools behind one MCP server so Claude Code defers them and Claude finds them with its own tool search. Tools aren't live: a stub server plays back each tool's output from the recorded run. Scored on whether Claude called every tool that worked in the recorded run, counting a call to a near-twin (tool-tool cosine ≥ 0.80; Toucan has the same tool on several servers) as covering it.

| | Deja | Deja, votes only | Claude Code's tool search |
|---|---|---|---|
| Called every tool that worked (or a near-twin) | 82.3% | **83.9%** | 72.4% |
| Same, exact tool name only | 62.0% | **63.0%** | 49.5% |
| First tool call worked | 79.2% | **79.7%** | 76.0% |
| Input tokens per task | **23,635** | 23,772 | 304,105 |
| Cost per task at API prices | $0.085 | **$0.080** | $0.545 |

Paired over tasks: Deja vs Claude Code's tool search on calling every needed tool, +9.9 points, 95% CI +4.7 to +15.1; votes only vs tool search, +11.5 points, 95% CI +6.2 to +16.7; Deja vs votes only, -1.6 points, 95% CI -4.7 to +1.0. On the first call the gap over tool search is smaller and not significant (+3.1 points, 95% CI -2.1 to +8.3). A preloaded loadout gets Claude to the needed tools more often, at about a thirteenth of the input tokens (Claude Code's deferred-tool list carries every tool name on every turn), and the graph hops add nothing here over the votes alone, matching the offline result: the memory is what wins. 7 of 199 tasks are left out because Opus 5.5's safeguards blocked at least one arm's run (false positives that persisted on retry). One model, one run, recorded outputs.

## Use it with your agent: the MCP proxy

The installable server above is the votes-only memory in SQLite. `proxy.py` is the same two tools with that memory kept
in HydraDB, which is what the tables in this README measure. The agent sees two tools, so it works with any MCP client:

- `deja_load_tools(task, more=[])`: the loadout for this task. Full schemas for the tools Deja picks within the token
  budget, plus one-line listings of the next few. `more=[names]` loads listed ones (logged as loadout misses).
- `deja_call(tool, arguments)`: forwards the call to the upstream server that owns the tool.

What it learns, from real calls rather than Toucan's generated questions: a tool whose call worked (`isError` false)
gets a `USED` edge from the task, one that only failed gets `FAILED` and counts toward quarantine; a task where nothing
worked is logged as unserved. The catalog is re-read from every upstream's `tools/list` at the start of each task and
synced to `(:Catalog)-[:LISTS]->(:Tool)`, so a dropped tool is never loaded again. Memory survives restarts (the graph,
plus a task log the in-memory mirror is rebuilt from).

`proxy_check.py` runs it end to end over real stdio (a scripted MCP client → `proxy.py` → three fixture MCP servers as subprocesses, HydraDB underneath, 110-token budget so loadouts have to choose): the agent sees 2 tools; a picnic task first got `calendar-list_events, weather-get_forecast`, the agent needed a note each time, and after 3 such tasks the loadout was `notes-add_note, weather-get_forecast`; a tool that failed 5 times in a row was quarantined (`weather-get_alerts`) and left out of the next loadout; after an upstream dropped `notes-search_notes` it was neither loaded nor listed, and calling it fails; a task where nothing worked was logged as unserved; a second proxy started alongside (a second session) served the learned picnic loadout and logged 0 tasks; and after a restart memory came back with 9 tasks (the 8 before, plus a task left open as if the client had killed the proxy) and the same picnic loadout.

**In Claude Code**, in front of eight real servers (time, fetch, git, memory, sequential thinking, Context7, Playwright,
DeepWiki: 58 tools). Two things the fixture test couldn't show, both now fixed:

- Claude Code defers MCP tools behind its tool search, so Claude first sees only the server's instructions. When they
  said just "call deja_load_tools first", Claude used its built-in WebFetch instead. Now the instructions and the tool
  description name the servers behind Deja. In the three tasks since, Claude used Deja after WebFetch was rate-limited,
  went straight to Deja when the task named DeepWiki, and answered "the time in Tokyo" with its own `date`, which is
  fine: Deja is for what the built-in tools don't cover.
- Claude Code kills its MCP servers on exit, so a task learned "when the next one starts or on shutdown" was lost at
  the end of each session. Now the open task is written to disk after every call and learned on the next start.

**Likely next tools.** When a call works, `deja_call`'s reply also carries full definitions of the tools learned to
go with it (`CO` edges from the tools that worked, plus the task's original ranking), up to half the loadout budget per
task. Offline (a reviewer's test, tasks after the first 400), topping up after the first calls beats loading the same
budget up front by about 1.5 points, and by 7–9 on tasks whose first loadout was partly right; votes only gets nearly
the same gain. In Claude Code, after one time-then-knowledge-graph task, a second such task got only the
time tool in its first loadout, and after that call the top-up returned `memory-search_nodes` and
`memory-create_entities`, the two tools Claude called next. Claude also calls tools from the one-line "also available"
list directly, guessing the arguments, so a loadout is a strong hint rather than a gate; the log records called tools
that weren't loaded.

Startup: Claude Code gets an answer in ~7 s; the upstreams start concurrently in the background (~14 s for these
eight), and the first `deja_load_tools` waits for them. Tool and task embeddings are cached on disk, so only the first
start pays for embedding long tool descriptions.

```bash
uvx deja install          # local SQLite memory. From a checkout: uv run deja install
# the HydraDB proxy, same two tools, memory in the graph:
BUCKET=deja-proxy ./hydra.sh
cp upstreams.example.json upstreams.json          # your servers, in the usual mcpServers format (command/args/env or url)
claude mcp add -s user deja -e DEJA_RAMP=20 -e DEJA_BUDGET=1000 -- uv run --directory "$PWD" python proxy.py upstreams.json
```

What it doesn't do yet: memory starts empty (Toucan's memory doesn't transfer, the tool names differ). On `deja serve` the memory weight ramps over the first `DEJA_RAMP` tasks (20 from `deja install`; 400 in the benchmark, fit on Toucan's 2,236-tool catalog). The abstain rule isn't applied, because it was fit on Toucan and would abstain on everything while memory is empty. Only one server learns at a time (a second session serves the loadouts it read at startup). It has seen a handful of real Claude Code tasks, not enough for real-traffic numbers. Exposing loaded tools natively (via `tools/list_changed`) instead of through `deja_call` is also left out: client support for refreshing tools mid-session varies. HydraDB remains the shared store behind `proxy.py`.

## Limitations

- **Synthetic questions, real execution.** Toucan's questions were generated by an LLM from each server's tool set, so
  similar tasks recur by construction, which favours any past-task memory (ours and the baseline's). Organic agent
  traffic may recur less. The similarity table above shows how much that matters: the lead over tool search is 20–30
  points in every band, including tasks whose closest past task is only loosely related (below 0.7 there are only 60
  tasks, so that row is noisy). Organic traffic would sit lower in the table. The tool calls and their results are real.
- **Step recall fits how these questions were written.** 98% of Toucan tasks split into steps because an LLM wrote them as
  multi-step requests; real prompts will split less often, and gain less from it.
- **Cold start.** Over its first 100 tasks Deja is level with its own hybrid base used as plain tool search (46% vs 45%,
  shuffle 1), not ahead: memory has little to offer yet. Memory's weight ramps up over the first 400 tasks; without the
  ramp, v5 was at 33% vs 45%. A hosted version would start warm from memory shared
  across a team's agents.
- **Abstaining is partial.** At 5% wrong abstentions it catches 31–46% of tasks with no fitting tool. The benchmark's
  "no fitting tool" labels come from held-out server clusters and an embedding-based substitute check, not from people.
  It misses near-topic gaps: "List my open GitHub issues and group them by repository" (reported by a reader; the catalog
  has no GitHub-issues tool) gets 16 GitHub-adjacent tools at confidence 0.89 (abstains below 0.82), because the closest
  past task, about trending GitHub repositories, is 0.76 similar. The rule measures topic, not whether a tool can do the action.
- **Failure detection is a text heuristic** on the recorded responses, hand-checked on a sample, not ground truth.

## What we measured and threw away

- **Shared entity memory** ("reuse IDs other agents already resolved") was our first headline, with kill criteria set
  before building. It failed them: binding precision was 21%, and even a perfect binder would save only 6.3% of lookups
  beyond a plain `(tool, args)` cache.
- **Graph signals for abstaining** (neighbour agreement, server spread, co-use coherence) added nothing over plain
  similarity; the abstain rule doesn't use them.
- **A cross-encoder "can a tool do this?" check for abstaining** (local MiniLM, Jina and bge rerankers, task vs the top
  8 tools). On the GitHub-issues query, which no tool can do, all three scored *higher* than 60–100% of answerable tasks:
  they judge topic relevance, like the similarity rule. They were also too slow on CPU (2–19 pairs/s). Dropped before
  the full benchmark; a model yes/no on the loadout is the next thing to try.
- **A reliability penalty** on top of learning from successes cut broken tools to 3% of loadouts but cost about 6 points.
  Too blunt; dropped.
- **Data-flow edges** (a value from one tool's output reappearing verbatim in a later tool's arguments) are real but rare.
  Removing them moves the result by 0.1 points, so they aren't part of the claim.
- **Real tool chains are shallow:** only 2.8% of traces have 3 or more calls linked by data flow. One-hop traversals are
  enough; deep path search isn't needed.
- **Offered vs called:** 43% of tasks *offer* tools from 2 or more servers, but 31% *call* tools on 2 or more servers.
  The tables use "called".
- **HydraDB on the local-filesystem store** can't publish index generations or hand a restarted node its write lease,
  because it lacks conditional PUT. Reads crawled (about 4 s) until we moved it onto S3 (RustFS) with `graph-indexer`
  running. `hydra.sh` runs all three containers.

## Run it

```bash
./hydra.sh                          # RustFS (S3) + HydraDB graph-node + graph-indexer; BUCKET=name picks a graph
uv sync
# data: two Kimi-K2 shards of Toucan-1.5M (about 310 MB)
for i in 00000 00001; do curl -L -o data/raw/kimi_$i.parquet \
  https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M/resolve/main/Kimi-K2/train-$i-of-00040.parquet; done
uv run python retr.py 2000          # prequential eval, 4 orderings -> data/results_v2_2000.json
uv run python hydra_store.py        # HydraDB loadouts == in-memory twin (asserts)
uv run python load.py 16            # 16 concurrent planners + 1 learner writing
uv run python outcome.py            # learning only from calls that worked -> data/outcome.json
uv run python abstain.py            # abstention benchmark (+ fallback switch point, now 0) -> data/abstain.json
uv run python lifecycle.py          # tool removal on HydraDB + mid-stream removal -> data/lifecycle.json
uv run python catalog_check.py      # tool removal through the server's loadout path -> data/catalog_check.json
uv run python subst_check.py        # removed tools with a live near-twin: votes passed along SUBSTITUTE -> data/subst_check.json
uv run --with matplotlib python charts.py docs/img
uv run python server.py             # bulk-load graph, held-out check, page + /api/loadout on :8090
./deploy.sh ubuntu@<vm>             # Ubuntu VM (x86_64 or arm64), opens port 80
uv run python product_check.py      # local MCP server end to end (no HydraDB) -> data/product_check.json
uv run python proxy_check.py        # the HydraDB proxy end to end -> data/proxy_check.json
uv run python success_weight.py     # votes weighted by Toucan's judge score; why in-memory misses happen -> data/success_weight.json
uv run python agent_bench.py prep && uv run python agent_bench.py run 199 && uv run python agent_bench.py report   # Claude Code, 3 arms -> data/bench.json
uv run python make_readme.py        # regenerate this README's tables from the results
```

`sim.py` is the killed entity-memory experiment, kept so those numbers reproduce. `spike_paths.py` is the hour-one
HydraDB spike (weighted paths, multi-type `MSpaths`, a concurrent writer).
