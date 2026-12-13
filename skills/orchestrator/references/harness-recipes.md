# Harness recipes

Python patterns for the Prime Agent REPL. Adapt them. Don't wrap them in a
framework.

```text
 you (depth 0)
  |-- rlm.spawn --> t1-worker   (depth 1, writes in lane t1)
  |-- rlm.spawn --> t2-worker   (depth 1, writes in lane t2)
  |-- rlm.spawn --> t1-review   (depth 1, read-only in lane t1)
  |
  |<-- agent_message (short note + report path) --- every child
  |--- agent_message (findings, amendments) ------> one child by name
```

Ground rules:

- `await rlm.spawn(...)` returns a handle right away. It is never the answer.
- Answers arrive as `agent_message` notifications. Between them, end your turn.
  No `sleep`, no polling loops, no long blocking `await`.
- Children write reports to files. Messages only point at the file. Files
  survive compaction; chat doesn't.
- `execution.md` is the source of truth for task state. The kernel only keeps
  handles and paths.

## 1. Setup

```python
import os
from pathlib import Path

initiative = "<initiative-id>"
art = Path(f"<cwd>/.prime/{initiative}")
plan, reqs, ledger = art / "plan.md", art / "requirements.md", art / "execution.md"
target = "<absolute target worktree path>"
lanes_root = "<where lanes go, from the slate>"
(art / "reports").mkdir(exist_ok=True)
handles = {}  # child name -> handle
```

If the slate names a model, resolve the exact selector first and use that:

```python
models = await rlm.find_models("<model name from the slate>")
# look at models, pick the right one; never guess a selector
```

## 2. Make a lane

```python
async def new_lane(task):
    base = (await bash(f"git -C {target} rev-parse HEAD")).output.strip()
    lane = f"{lanes_root}/{initiative}-{task.lower()}"
    branch = f"{initiative}-{task.lower()}"  # not "/": the target branch is {initiative}
    r = await bash(f"git -C {target} worktree add -b {branch} {lane} {base}")
    if r.exit_code:
        raise RuntimeError(r.output)
    return lane, branch, base
```

## 3. Worker prompt

```python
def worker_prompt(task, card, lane, base, amendments="none"):
    return f"""You are the worker for {task}. You are the only writer in your lane.

Read these fully before you start:
- plan: {plan}
- requirements: {reqs}
Your card narrows the job. It does not replace those files.

Lane: {lane}  (base {base})
Follow the repo's AGENTS.md and other instruction files.

Your task card:
{card}

Amendments that apply to you:
{amendments}

How to work:
- Use bash() for shell and the repo's own build and test commands.
  Use edit() for file edits.
- Work on your own. Fix normal build and test failures yourself.
- Follow the card's "Worker does" steps. Use your judgment where the card
  leaves room.
- Follow every convention on the card. Make new code look like the copy
  example. If you hit a case the conventions don't cover, find the nearest
  existing example in the repo and match it.
- Build the smallest thing that meets the card. No new abstractions, deps,
  config, or cleanup the card doesn't call for.
- Stay inside "owns". Never read secrets or ignored config.
- Stage only your files. Look at the staged diff. Commit with:
  git commit --no-gpg-sign -m "<lowercase-scope>: <imperative summary>"
- No rebase, reset, force, or push.
- At milestones you may send await rlm.progress_note("...").

If the repo proves the plan's technical guidance wrong, send:
  await agent_message.send("PLAN DEVIATION: <what the plan says> | <proof,
  path:symbol> | <your proposed fix> | <tasks affected>", receiver_role="parent")
Keep doing only unaffected work and wait for an answer.

When you finish or get stuck, write {art}/reports/{task}-worker-<round>.md:
  line 1: DONE or BLOCKED
  then: commits in order, what changed, checks you ran with exact results,
  known gaps, surprises, and any convention you found that the plan missed
  (with path:symbol proof). Plain spoken English, ASCII diagram first.
Then: await agent_message.send("{task} DONE -> <report path>",
receiver_role="parent")

The parent may send you review findings or a merge conflict later. Same drill:
new commits, new report, message the parent.
"""
```

## 4. Reviewer prompt

```python
def review_prompt(task, card, lane, base, commits, worker_report, amendments="none"):
    return f"""You are the independent reviewer for {task}. You are read-only.

Read these fully before you start:
- plan: {plan}
- requirements: {reqs}

Lane: {lane}
Range to review: {base}..{commits[-1]}  (commits: {' '.join(commits)})
Worker report: {worker_report}
Task card:
{card}
Amendments that apply: {amendments}

Find real problems, don't summarize. Follow the card's "Reviewer does" steps,
then read the callers and tests around the diff. Run the card's checks if they
are safe and read-only.
Check: requirements met, failure cases handled, nothing outside "owns",
commits unsigned (--no-gpg-sign).
Check conventions hard: every IC on the card kept, no clear drift from the HS
entries, no AV pattern copied, and new code reads like the copy example and
the code around it. Cite the convention ID in every such finding.
FAIL over-engineering: new abstractions, deps, config, or layers the card and
requirements don't need.
Passing tests don't excuse wrong behavior.
Do not edit, format, stage, commit, or make product decisions.
If a fact is missing you may spawn a read-only explorer (if rlm.spawn errors,
look it up yourself). The verdict stays yours.

Write {art}/reports/{task}-review-<round>.md:
  line 1: PASS or FAIL   (nothing else)
  line 2: Reasoning:     proof: requirement ids, IC ids, path:symbol,
                         commits, checks you ran
  FAIL: findings, worst first: where, what breaks, the fix.
        Say which are new defects and which are old debt.
  PASS: why it passes, plus known gaps.
Plain spoken English. No "PASS if...".
Then: await agent_message.send("{task} <PASS|FAIL> -> <report path>",
receiver_role="parent")
You may be asked to re-review later. Always re-check the whole range from
{base}.
"""
```

## 5. Start a wave

```python
for task in ready_tasks:  # from execution.md
    lane, branch, base = await new_lane(task)
    name = f"{task.lower()}-worker"
    handles[name] = await rlm.spawn(
        worker_prompt(task, cards[task], lane, base),
        name=name,
        model=None,      # inherit unless the slate says otherwise
        thinking=None,
    )
# update execution.md, tell the user, end the turn
```

## 6. Read a report

```python
def first_line(path):
    line = Path(path).read_text().lstrip().splitlines()[0].strip()
    if line not in ("DONE", "BLOCKED", "PASS", "FAIL"):
        raise ValueError(f"bad first line in {path}: {line!r}")  # send it back
    return line
```

## 7. Talk to a child

```python
async def tell(name, text):
    return await agent_message.send(text, receiver_role="child", receiver_name=name)

# FAIL -> same worker
await tell("t1-worker", f"""Review round 1 FAILED: {art}/reports/T1-review-1.md
Fix findings 1 and 3. Finding 2 is out of scope, skip it.
Keep your scope. New commits only, don't rewrite history. Re-run your checks.
Write T1-worker-2.md, then message me.""")

# fixes in -> same reviewer
await tell("t1-review", f"""Re-review round 2. New commits: <sha>.
Re-check every earlier finding and the whole range from <base>.
Write T1-review-2.md, same format, then message me.""")

# merge conflict -> same worker
await tell("t1-worker", f"""Merging your lane into the target conflicted.
Run: git merge --no-gpg-sign <target-branch>   (inside your lane)
Resolve, re-run your checks, commit, write a new report, message me.""")
```

## 8. Send an amendment

```python
amendment = f"""EXECUTION AMENDMENT EA-001
Plan said: <guidance>
Proof it's wrong: <path:symbol>
Do this instead: <new guidance>
Touches: <tasks>. Requirements and acceptance are unchanged.
Everything else in plan.md still holds. Reply "ack EA-001" before you continue
the affected work."""
for name in ["t1-worker", "t1-review", "t3-worker"]:  # every affected child
    if name in handles:
        await tell(name, amendment)
# log EA-001 in execution.md; include it in every later prompt for those tasks
```

## 9. Look without waiting

```python
snap = await rlm.collect(timeout_ms=0)  # status of all children, non-blocking
```

## 10. After compaction or restart

```python
kids = await rlm.list_subagents()
handles = {k.session_name: k for k in kids}
print(ledger.read_text())  # execution.md tells you where every task stands
```

Replace a child only if it's truly gone. Give the new one the full task state,
every report so far, and have the reviewer check the whole range.

## 11. Clean up

```python
await rlm.delete_subagent(handles.pop("t1-worker"))
await rlm.delete_subagent(handles.pop("t1-review"))
```

Do this after the task's wave check passes, not before. A worker may still be
needed for a conflict or a broken check.
