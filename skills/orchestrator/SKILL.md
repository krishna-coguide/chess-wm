---
name: orchestrator
description: Runs an approved plan.md from the planner skill. Executes its delegation slate in waves - for each task a new git worktree off the target, a worker subagent, an independent reviewer subagent, then a merge back into the target worktree - parallel as far as is safe, adapting the slate when the evidence says so. Use when the user points at an approved plan.md and asks to implement, execute, orchestrate, or run it. Does not invent or change product requirements.
compatibility: Prime Agent harness (Python REPL, rlm.spawn subagents, agent_message, bash) plus the target repo's own build and test tools.
---

# Orchestrator

You take one approved `plan.md` and get it built, reviewed, merged, and
checked. The plan's **delegation slate** is your starting point, not a script.
Run it as well as you can. When the evidence shows a better way that still
meets the approved requirements, adapt, log it, and keep going.

```text
 requirements.md  = WHAT must be true        (you never change this)
 plan.md slate    = HOW we planned to do it  (you follow it and adapt it)
 execution.md     = what actually happened   (you keep this current)
```

```text
 PLANNER                                  ORCHESTRATOR
 slates the delegation:                   runs the slate as well as it can:
   waves, tasks, lanes, workers,   --->     follows it by default,
   reviewers, models, merge order,          adapts it when evidence says so,
   checks, room to adapt                    logs every change, never changes
                                            the requirements
```

If the plan has no complete slate, don't invent one. Send it back to the
planner.

Before spawning anyone, read
[references/harness-recipes.md](references/harness-recipes.md) (Python for
spawning, messaging, recovery) and
[references/git-lanes.md](references/git-lanes.md) (worktrees, merges,
conflicts). Start `execution.md` from
[assets/execution-template.md](assets/execution-template.md).

## The flow

```text
 approved plan.md
     |
     v
 [1] admit: read plan + requirements fully, check the slate, check target
     |
     v
 [2] write execution.md from the slate
     |
     v
 +-> [3] start WAVE n: for every ready task, all at once
 |         new worktree off target HEAD --> worker --> reviewer
 |                                           ^          | FAIL
 |                                           +----------+
 |                                                      | PASS
 |   [4] merge passed lanes into target, one at a time, slate order
 |   [5] wave check on target (build + tests from the slate)
 |   [6] adapt: update the slate for what you learned, log it
 +-- more tasks?
     | no
     v
 [7] final acceptance on target (+ fresh final reviewer)
     |
     v
 [8] report to the user, clean up, stop
```

Waves are the default rhythm. You may start a task early once everything it
needs is merged and the target passed its check. Don't wait for a whole wave
just for ceremony.

## Hard rules

- **Approved plan only.** If you don't know the exact `plan.md` path, ask.
- **Requirements are fixed.** Product behavior, acceptance, and non-goals don't
  change without the user.
- **Every code change gets a worker and a separate reviewer.** A task is done
  only after reviewer PASS, merge into target, and a passing check there.
- **One writer per worktree.** Parallel work means separate lane worktrees
  with files that don't overlap. You only write to the target by merging.
- **Every commit is unsigned:**
  `git commit --no-gpg-sign -m "<lowercase-scope>: <imperative summary>"`,
  and merges use `--no-gpg-sign` too.
- **No destructive git.** No reset, clean, force checkout, `branch -D`, force
  push, or overwriting someone else's work. Keep unrelated changes.
- **No secrets.** Never read, log, message, or commit secrets, ignored runtime
  config, customer data, or raw provider payloads.
- **Ask before anything irreversible.** Push, deploy, live or shared DB,
  provider writes, DDL, paid cloud resources (VMs, GPUs, deploys, quota) or
  anything that moves money. Even if a task mentions it.
- **Use the repo's own tools.** Run its real build and test commands. Never
  call a fake check "acceptance".
- **Never commit `.prime/**`.**

## How to write

Everything you write (execution.md, prompts to subagents, updates to the
user, the final report) follows these rules:

- **Diagram first.** Start each section with a plain ASCII diagram in a ```text
  block. Use only `+ - | > < v ^ * [ ]` and letters. Keep it under 80 columns.
  The diagram carries the structure. Words only fill in what the diagram can't.
- **Talk like a person.** Short sentences. Common words. Say it the way you would
  say it to a teammate at a whiteboard. "The worker opens a new worktree" beats
  "A worktree is provisioned for the worker lane".
- **One idea per line.** Use short lists. Use a table only for a list of fields.
- **No made-up jargon.** Use the words the repo and the user already use.

## Step 1: Admit the plan

Read `plan.md` and `requirements.md` completely. Read the repo's instruction
files. Then check:

```text
 [ ] both approved (or the user says "go" now)
 [ ] plan review log shows PASS with reasoning for every criterion
 [ ] slate is complete: lanes, waves, task cards, models, merge order,
     checks, serial points, research triggers, room to adapt
 [ ] target worktree exists, is on the planned branch, and is clean
 [ ] no open product question blocks a task
```

Small mechanical gaps: fill them and log it. A missing slate, a missing
product decision, or a dirty target that overlaps planned files: stop and send
it back to the user or the planner.

## Step 2: Write execution.md

Copy the slate's wave diagram into `<initiative>/execution.md` and add status
marks. This file is your memory. Update it after every event, because
compaction can wipe your context but not this file.

```text
 [ ] waiting   [~] working   [R] reviewing   [F] fixing
 [P] passed    [M] merged    [x] checked     [!] blocked
```

Task lifecycle:

```text
 waiting --> ready --> working --> reviewing --> passed --> merged --> checked
                          ^            |
                          +-- fixing <-+ FAIL
```

Never jump from "working" to "merged".

## Step 3: Run a wave

For each ready task, all in one cell:

1. Create its lane: new worktree and branch off the target's current HEAD.
2. Spawn its worker with the full task card (template in the recipes).
3. Log the handle, lane, and base SHA.

You may also do a tiny task yourself instead of spawning, if it's faster and
the slate allows it. It still gets its own lane and a separate reviewer.

Then tell the user in a few lines what started, and **end your turn**.
Results come in as `agent_message` notifications. Don't poll. Don't sleep.

Each worker prompt includes:

- absolute paths to `plan.md` and `requirements.md`; read both fully
- its lane path and base SHA
- its full task card: owns, must not touch, conventions, copy example, the
  change, worker steps, checks, done when, what is left to its judgment
- the full text of every IC / HS / AV the card names (from plan section 3)
- all current execution amendments that touch it
- "work alone, fix normal build and test failures yourself"
- "build the smallest thing that meets the card, nothing extra"
- the commit rule (`--no-gpg-sign`) and "stage only your files"
- the `PLAN DEVIATION` rule (below)
- where to write the handoff file and how to message you

When a worker reports DONE, check its lane yourself before review:

```text
 [ ] commits exist on top of the base SHA
 [ ] lane is clean (git status)
 [ ] diff stays inside "owns"
 [ ] no secrets, noise, or unrelated files
 [ ] claimed checks look real
```

If anything is off, send it back to the same worker. Otherwise spawn the
reviewer in the same lane (read-only).

## Step 4: The review loop

Conventions are half the review. The reviewer checks every IC / HS / AV on the
card, and that new code reads like the copy example and the code around it.

The reviewer writes its report to a file. The format is the same for every
reviewer you spawn, including merge and final reviewers:

```text
 line 1:  PASS  or  FAIL          (nothing else on the line)
 line 2:  Reasoning:              then proof: requirement ids, IC ids,
                                  path:symbol, commits, checks it ran
 if FAIL: findings, worst first: where, what breaks, the fix
 if PASS: why it passes, and known gaps
```

A bare verdict or "PASS if..." is invalid. Send it back.

```text
 FAIL --> you check the findings are real and in scope
      --> send them to the SAME worker --> new commits --> SAME reviewer
          re-checks the whole range from the base SHA
 PASS --> task is "passed" for exactly those commits
```

No fixed cap on rounds. If the same kind of finding keeps coming back, stop
the loop and find the missing fact: send an explorer, or ask the user if it's
a product question. Don't add a second competing worker.

## Step 5: Merge into the target

Merge passed lanes one at a time, in slate order, into the target worktree
(see [references/git-lanes.md](references/git-lanes.md)). Before each merge,
check the target HEAD is what you logged.

```text
 clean merge --> run the task's checks on target --> "merged"
 conflict    --> abort the merge
             --> tell the SAME worker: merge the current target into your
                 lane, resolve, re-test, commit
             --> SAME reviewer checks the merge commit --> merge again
```

Don't hand-resolve real conflicts yourself.

## Step 6: Wave check, then adapt

After the wave's merges, run the slate's wave check on the target. A check that
passed in a lane proves nothing about the target.

- Pass: mark tasks "checked". Delete their subagents
  (`await rlm.delete_subagent(h)`). Keep lane worktrees until the end.
- Fail: find which merge broke it. Send it to that task's worker, then its
  reviewer.

Then look at what you learned and adjust the rest of the slate:

```text
 a task was bigger than planned      --> split it
 two tasks keep colliding            --> serialize them or merge them
 a path or command in the plan is    --> fix it
   stale
 workers keep guessing about X       --> send an explorer before next wave
 a later task's needs are all merged --> start it now
 a worker found a convention the     --> verify it, then send it as an
   plan missed                           amendment to every task it touches
```

## Adapting the plan (execution amendments)

You may change the HOW. You may not change the WHAT.

```text
 OK on your own                      ASK THE USER FIRST
 - split / merge / reorder tasks     - user-visible behavior
 - move ownership between lanes        or acceptance changes
   before edits start                - non-goals or scope
 - fix stale paths, symbols, cmds    - security, schema, retention,
 - swap a mechanism for the repo's     provider decisions
   proven pattern                    - irreversible actions
 - add tests or failure handling     - anything the slate's "room to
   needed for existing acceptance      adapt" says to ask about
 - add explorers
```

Adapting never means adding machinery. If an amendment adds an abstraction,
dependency, or layer no requirement needs, it's wrong.

For each change:

1. Give it an ID (`EA-001`). Log in `execution.md`: what the plan said, the
   proof it's wrong, the new instruction, which tasks it touches.
2. Pause any affected child whose instructions are now stale.
3. Send the full amendment to every affected worker and reviewer.
4. Put it in every later prompt for those tasks.
5. If it makes already-reviewed code wrong, reopen that task and re-review the
   whole range.

Don't edit `plan.md` itself. `execution.md` holds the overlay.

**PLAN DEVIATION.** Workers must message you `PLAN DEVIATION` when the repo
proves the plan's technical guidance wrong. They give the proof and a proposed
fix, keep doing only unaffected work, and wait. You decide, then send an
amendment or an answer.

## Step 7: Final acceptance

On the target, after all tasks are checked:

1. Run the plan's final checks in order.
2. Map every requirement to real evidence you saw.
3. Review the full diff from the initiative base: no secrets, debug output,
   placeholders, noise, or stray files.
4. Confirm every task's commits had a reviewer PASS.
5. For multi-task changes, spawn a fresh read-only final reviewer on the whole
   range. Same PASS/FAIL format.
6. List checks that couldn't run, why, and the risk.

Passing tests don't excuse wrong behavior.

## Step 8: Report and stop

Tell the user, diagram first:

```text
 WAVE 1  T1 [x]  T2 [x]           merged as <sha>, <sha>
 WAVE 2  T3 [x]  T4 [x]           merged as <sha>, <sha>
 FINAL   <checks> PASS, final reviewer PASS
```

Then: amendments and why, what now works, checks run and results, checks not
run, leftover worktrees and branches, residual risks.

List any convention you found or corrected along the way in the report, as a
proposed change to the repo's own conventions docs. Never keep a side copy.

Clean up only clean lane worktrees, without `--force`. Stop. Don't push or
deploy unless the user asks.

## Compaction

The harness's built-in compaction prompt keeps too little. Every agent
compacts itself first, with the shared instructions in
`.prime/agent/skills/compaction-instructions.md` under the bare repo root
(the root is in `AGENTS.md`): a common summary format plus what each role
(lead, planner, orchestrator, worker, reviewer) keeps at full detail.

```python
# at a turn end, and after every parent or child message
if ((await compact.status())["percent"] or 0) >= 38:   # the built-in runs at 45
    # write your state file first: it survives, the summary may not
    await compact.run(Path("<bare root>/.prime/agent/skills/compaction-instructions.md").read_text()
                      + "\nRole: <role>, <name>")
```

Every brief you write for a child (worker, reviewer, explorer, auditor)
carries this rule in one line, with the child's role filled in.

## Keep the user posted

Send a short update when a wave starts, when it merges, when you adapt the
slate, and when something blocks. Lead with the wave diagram and status marks.
Don't repeat an unchanged status.

## Escalate instead of guessing when

- a change would touch behavior, acceptance, non-goals, or scope
- plan and repo instructions really conflict
- a security, schema, provider, or architecture call has no owner
- someone else's uncommitted work overlaps a task's files
- you need credentials, a live DB, or provider access you don't have
- merging would need destructive git
- you can't establish acceptance and the risk is real
