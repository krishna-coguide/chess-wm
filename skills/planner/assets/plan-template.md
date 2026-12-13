# <Title> - plan

```text
 Initiative:     <initiative-id>
 Status:         Draft - under review | Awaiting approval | Approved
 Requirements:   requirements.md
 Target:         <target worktree path>  on branch <branch>  at <short sha>
 Updated:        <YYYY-MM-DD>
```

This is the technical roadmap. Name real files, functions, types, and
commands. A strong engineer new to this repo should be able to do any task
from its card alone. Don't go past that: leave room for the worker's judgment.
Plain spoken English. Diagram first in every section.

## 1. The picture

How the change fits into the code. Mark changed parts with `*`, new parts
with `+`, untouched parts plain.

```text
 http route* --> handler* --> service+ --> repo --> postgres
                                 |
                                 +--> provider client (do not touch)
```

Then a short walk-through in dependency order. What changes, what stays, where
data or control crosses a boundary.

Do-not-touch:

- `<path>` - <why>

## 2. Plan review criteria

Written before everything below. Each one is something a reviewer can PASS or
FAIL with proof.

| ID      | Pass when                                     | Proof needed         | Reviewer    |
|---------|-----------------------------------------------|----------------------|-------------|
| PRC-001 | every FR and F is covered, nothing extra      | requirements.md      | function    |
| PRC-002 | every IC/HS/AV proven; cards cite them + copy | path:symbol, tests   | conventions |
| PRC-003 | boundaries and do-not-touch respected         | section 1            | conventions |
| PRC-004 | nothing built that no requirement needs       | sections 1, 3, 4.4   | conventions |
| PRC-005 | flows, failures, and checks actually work     | code paths, commands | execution   |
| PRC-006 | the slate is complete; every card is doable   | section 4            | execution   |

## 3. Conventions

How this codebase does things in the area we touch. Workers follow these.
Reviewers check them. Taken from the repo's own conventions docs and
re-checked against the code today.

```text
 IC  hard rule     break it = bug / unsafe / broken contract  --> reviewer FAILs
 HS  house style   how this repo does it, follow by default    --> reviewer FAILs
                   clear drift in new code
 AV  avoid         exists in the repo, must not be copied
```

Hard rules:

```text
 IC-001  <rule>
         why:     <what breaks otherwise>
         proof:   <path:symbol>, <path:symbol>
         applies: T1, T3
```

House style (naming, module layout, errors, logging, config, tests, commits):

```text
 HS-001  <how it's done here>
         proof:   <path:symbol>, <path:symbol>
         copy:    <best existing example>
         applies: T1, T2
```

Avoid:

```text
 AV-001  <old pattern>  in <path>  -- because <legacy / being removed / bug>
         do instead:  HS-00x
```

Nearest neighbors (the existing thing each new thing should look like):

```text
 new endpoint POST /x   -->  copy  src/api/routes/y.rs + src/handlers/y.rs
 new migration          -->  copy  migrations/<recent one>
 new test               -->  copy  tests/<similar>.rs::<test>
```

### Simpler options we chose

The smallest change that meets the requirements. List fancier ideas you
dropped so nobody brings them back.

- Not doing <abstraction / new crate / config flag> - because <no requirement
  needs it>; instead <reuse X at path:symbol>

## 4. Delegation slate

This is what the orchestrator runs. It is the starting point; section 4.8 says
how far it may adapt.

### 4.1 Lanes

```text
 target worktree:  <path>   branch <branch>
 lane worktrees:   <dir matching `git worktree list`>/<initiative>-<task>
 lane branches:    <initiative>-<task>  (not <initiative>/<task>: git can't
                   have that next to the target branch <initiative>)
 each lane starts from the target HEAD at the start of its wave
```

### 4.2 Waves

```text
 WAVE 1 (from H0)
   +-- T1 <name> ---------+
   +-- T2 <name> ---------+--> merge T1, T2 --> check: <cmd> --> H1
   +-- E1 explore <topic> (read-only, feeds T4)

 WAVE 2 (from H1)
   +-- T3 <name> ---------+
   +-- T4 <name> ---------+--> merge T3, T4 --> check: <cmd> --> H2

 FINAL on H2: <full check cmds> --> final reviewer (fresh, read-only)
```

Why this split: <one or two lines>.

### 4.3 Roles and models

```text
 worker     <inherit | model selector>  thinking <inherit | level>
 reviewer   <inherit | ...>             thinking <...>
 explorer   <inherit | ...>             thinking <...>
```

Name a model only with a reason. The orchestrator resolves it with
`rlm.find_models`.

### 4.4 Task cards

Repeat for each task.

#### T1 - <outcome>

```text
 wave 1 | needs: none | covers: FR-001, F-002
 owns:           <paths / symbols>
 must not touch: <paths / behaviors>
 conventions:    IC-001, HS-001, HS-003   (AV-001: don't copy <x>)
 copy:           <path of the nearest existing example>
```

Now: <what the code does today, 1-3 lines, path:symbol>

The change:

```text
 src/api/routes.rs   route POST /x  --> handlers::create_x       (new)
 src/handlers/x.rs   create_x(State, Json<CreateX>) -> Result<..> (new)
                       calls service::x::create
 src/service/x.rs    create(&Db, CreateX) -> Result<X, XError>    (new)
                       uses existing repo::x::insert (do not change it)
```

Worker does:

1. Read <files>, the copy example, and the conventions above.
2. <first edit, exact place, exact behavior>
3. <next edit>
4. Add test `<path>::<test_name>` for FR-001 and `<test_name>` for F-002.
5. Run the checks below until green. Commit with `--no-gpg-sign`.

Left to the worker: <helper names, internal structure, small refactors inside
owned files>.

Checks:

```text
<exact command>      (real | representative | fake | read-only inspection)
```

Done when:

- [ ] <testable condition tied to a requirement>
- [ ] failure cases tested
- [ ] diff has nothing outside "owns"
- [ ] nothing added that the card doesn't call for
- [ ] commits use `git commit --no-gpg-sign`

Reviewer does:

1. Read the full diff from the base.
2. Confirm <the risky part> at <path:symbol>.
   Check each convention on the card. New code should read like the copy
   example.
3. Run <check>. Try <failure case> by hand or by test.
4. FAIL if: <specific wrong outcome>, a broken IC, clear HS drift, a copied
   AV pattern, scope leaks, or new machinery no requirement needs.

### 4.5 Merge order and checks

```text
 wave 1: merge T1 then T2 into target --> <check cmd>
 wave 2: merge T3 then T4             --> <check cmd>
 final:                                --> <full check cmds>
```

### 4.6 Serial points

```text
 Cargo.lock / migrations / <wiring file>  -->  owned by T<n> only
```

### 4.7 Research triggers

- If <repeated review failure / surprising code / unknown provider limit>,
  send an explorer to answer <question> before the worker continues.

### 4.8 Room to adapt

The orchestrator may, on its own (and logs each change):

- split, merge, or reorder tasks if requirement coverage stays the same
- start a task early once everything it needs is merged and checked
- fix stale paths, symbols, or commands
- add explorers, tests, or failure handling needed for existing acceptance

It must ask the user before:

- changing user-visible behavior, acceptance, or non-goals
- security, schema, retention, or provider decisions
- anything irreversible: push, deploy, live data, provider writes, paid
  cloud resources (VMs, GPUs, deploys, quota) or anything that moves money
- <initiative-specific line, if any>

## 5. Failure cases across the change

```text
 <failure> --> detected by <signal> --> must <behavior> --> owned by T<n>
                                                          --> checked by <check>
```

Think about: bad input, auth, partial writes, provider timeouts and retries,
races and cancellation, migrations and rollback, a worker that stalls, review
that keeps failing.

## 6. Requirement map

```text
 FR-001 --> T1 --> <test/check>
 FR-002 --> T2, T4 --> <test/check>
 F-001  --> T1 --> <test/check>
```

## 7. Final acceptance

1. <full build / lint / test command>
2. <end-to-end scenario from requirements.md>
3. scoped diff review: no secrets, no noise, nothing outside the plan

Checks that can't run: <which, why, who owns the gap>. Fakes and reading code
are not acceptance. Say so honestly.

## 8. Risks and open questions

- <risk> - proof: <source> - blocks execution? yes/no - <mitigation>

## 9. Plan review log

```text
 round 1:  function FAIL (PRC-001: F-003 missing)        --> fixed in 4.4 T2
           conventions FAIL (PRC-002: HS-002 seen once) --> dropped, T3 now
                                                           copies src/x.rs
           execution FAIL (PRC-006: T2/T3 both edit router.rs) --> T3 to wave 2
 round 2:  function PASS, conventions PASS, execution PASS
```

Reports: `reviews/<lane>-<round>.md`

## 10. Approval

- Approved by: <name or pending>
- Date: <YYYY-MM-DD or pending>
