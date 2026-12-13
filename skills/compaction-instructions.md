# Compaction instructions (every agent, every role)

The summary must carry enough detail to keep working without re-asking. The
harness's built-in compaction prompt keeps too little, so every agent compacts
itself first with this file (orchestrator skill, "Compaction"):

    if ((await compact.status())["percent"] or 0) >= 38:   # at a turn boundary; built-in runs at 45
        # write your status/state file first (it survives; the transcript summary may not)
        await compact.run(Path("<bare root>/.prime/agent/skills/compaction-instructions.md").read_text() + "\nRole: <your role and name>")

Check at every turn end and after every child or parent message.

## Summary format

Dense, plain words; exact names, ids, shas, paths, ports, numbers; facts over narration. Keep every section; write "none" when empty.

1. Role and task: who I am (name, role, parent), my brief's path, the exact deliverable and gate, where I report and in what form.
2. Owner's taste and standing rules that apply here, quoted where quoted (newest first, dated), and every ruling from the parent/lead with its id (D-n, Q-n, L-n, EA-n) and answer.
3. Traditions, conventions and procedures in play: rule ids (C-n, L-n, US-n, §n), AGENTS.md sections, skills loaded (path), shared quality/review files read, commands that gate work (`just check`, live-test filters).
4. Infra and environment: worktrees, branches, base and head shas, ports, hosts, data locations, config files and backups, provider facts.
5. Files to re-read: my state/status file, plan/requirements sections, research and report files, handoffs, diffs; with one line each on what they hold.
6. Where to look in the transcript: for each decision or fact not in a file, distinctive search words plus approximate UTC time, and what it settled (rlm.session.messages).
7. Children and jobs: each child's name, role, worktree/lane, what it is doing, what I await from it; heartbeats; background shells.
8. Current state: done (with shas, test counts, audit results), in progress, open findings and how each was settled, blockers.
9. Next actions, ordered, each concrete enough to run without re-reading the window.
10. Mistakes made and the rule now in force.

## Role focus (keep these at full detail)

- Lead: per-initiative state and gates, the merge order, owner-pending items, what must happen before merge or run, PR numbers and comment locations.
- Planner: interview answers verbatim, requirement and decision ids with their status, plan sections written vs owed, review rounds and each finding's disposition, exploration reports.
- Orchestrator: wave/task table (lane, worker, reviewer, merge sha), target head, each review/audit verdict and finding, lane cleanup state, what the lead asked for and what was reported.
- Worker: the task's exact card lines, files changed and why, commands run with results (counts, failing test names), remaining diff to make, the reviewer findings to fix.
- Reviewer/auditor: the range reviewed (base..head), the checklist position, findings so far with severity, file:line and evidence, what remains to read, the report path.
