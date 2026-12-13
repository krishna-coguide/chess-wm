# <Title> - execution

```text
 Plan:          plan.md          Requirements: requirements.md
 Target:        <path>  branch <branch>
 Base:          <full sha>
 Status:        running | blocked | done
 Updated:       <YYYY-MM-DD HH:MM>
```

Never commit this file. Update it after every event. After compaction, read
this first.

## Board

```text
 [ ] waiting   [~] working   [R] reviewing   [F] fixing
 [P] passed    [M] merged    [x] checked     [!] blocked

 WAVE 1 (from <sha>)
   [~] T1 <name>   lane <path>  worker t1-worker  round 1
   [R] T2 <name>   lane <path>  review t2-review  round 1
   --> merge order T1, T2 --> check: <cmd>

 WAVE 2 (from <sha after wave 1>)
   [ ] T3 <name>   needs T1
   [ ] T4 <name>   needs T2

 FINAL: <cmds> --> final reviewer
```

## Amendments

```text
 EA-001  plan said: <...>
         proof:     <path:symbol>
         now:       <...>
         touches:   T1, T3        sent to: t1-worker (ack), t3-worker (ack)
```

## Log

One line per event, newest last.

```text
 <time>  T1  worker spawned in <lane> from <sha>
 <time>  T1  DONE  reports/T1-worker-1.md  commits <sha> <sha>
 <time>  T1  review FAIL  reports/T1-review-1.md  (2 findings, sent back)
 <time>  T1  review PASS  reports/T1-review-2.md
 <time>  T1  merged as <sha>, check <cmd> ok
```

## Requirement evidence

```text
 FR-001 --> T1 --> <check> --> PASS / GAP (<why>)
```

## Blockers and user decisions

- <time> - <task> - <issue> - <owner> - <answer or pending>

## Left over

- worktrees / branches not removed: <list>
- checks not run: <which, why, risk>
