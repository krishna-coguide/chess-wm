# Git lanes and merging

```text
 target worktree  (branch B, HEAD = H)
   |
   +--> lane T1: worktree + branch <initiative>-t1, from H
   +--> lane T2: worktree + branch <initiative>-t2, from H
   |
   |   ... worker commits, reviewer PASS ...
   |
   +<-- merge <initiative>-t1   (one at a time, slate order)
   +<-- merge <initiative>-t2
   |
   v
 wave check on target --> new HEAD H' --> next wave's lanes start from H'
```

Run every command from the repo's own environment with `bash()`.

## 1. Before the first wave

```bash
git -C <target> status --short          # must be clean, or not overlap the plan
git -C <target> branch --show-current   # must match the slate
git -C <target> rev-parse HEAD          # log it as the initiative base
git -C <target> worktree list           # see where worktrees live
```

## 2. Where lanes go

Follow the layout `git worktree list` already shows.

```text
 bare repo layout   <repo>.git/<worktree>    -->  <repo>.git/<initiative>-<task>
 normal layout      <repo>/ (main checkout)  -->  <repo>-lanes/<initiative>-<task>
```

Never reuse a path or branch that belongs to another lane.

```bash
git -C <target> worktree add -b <initiative>-<task> <lane> <base-sha>
```

If the repo has submodules: `git -C <lane> submodule update --init --recursive`
(no `--remote` unless told), one lane at a time (shared config lock). Fresh
worktrees build cold. If the repo documents a shared build cache, use it.

Run a lane's checks through that lane's own dev environment (for a Nix repo:
`nix develop -c bash -c '<checks>'` from the lane root). Your shell carries the
toolchain of the worktree you started in, so a lane that changed its lock file
is otherwise tested with the old toolchain.

## 3. Who touches what

```text
 lane:    worker writes  -->  reviewer reads  -->  worker fixes  --> ...
 target:  only you, and only by merging
```

- You don't edit, format, or "help" inside a lane while its worker is active.
- Lock files, migrations, shared schemas, and the main wiring file go to one
  task at a time, as the slate's serial points say.

## 4. Check a lane before review

```bash
git -C <lane> status --short
git -C <lane> log --oneline <base>..HEAD
git -C <lane> diff --stat <base>...HEAD
git -C <lane> diff --check <base>...HEAD
```

Read the full diff, not just the owned paths, to catch leaks. Uncommitted
changes are not part of the review. Send them back to the worker.

## 5. Merge a passed lane

```bash
git -C <target> status --short          # still clean
git -C <target> rev-parse HEAD          # still what execution.md says
git -C <target> merge --no-ff --no-gpg-sign -m "merge <initiative>-<task>" <initiative>-<task>
```

Before merging, review fixes are folded into the commit they fix, in the
child's own unmerged lane only: `git commit --amend` for the last commit, or
`git commit --fixup <sha>` + scripted `git rebase -i --autosquash <lane base>`.
After a merge, a fix is a new commit; if a later decision undoes merged work
before the PR, rebuild the unpushed target as a clean series whose final tree
equals the old head (backup branch first, per-commit checks, reviewer
range-diff).

Merge only the exact commits the reviewer passed. If the lane moved after the
PASS, it needs a new review first. If the repo or the slate wants linear
history, use `git -c commit.gpgSign=false cherry-pick <sha>...` with exact
SHAs instead.

## 6. Conflicts

```text
 merge conflicts
   --> git -C <target> merge --abort
   --> same worker, in its lane: git merge --no-gpg-sign <target-branch>
       resolve, re-test, commit
   --> same reviewer checks the merge commit
   --> you merge again (should be clean now)
```

Never reset or force your way out. Only fix a conflict yourself if it is
purely mechanical and the slate allows it.

## 7. After merging

```bash
git -C <target> log --oneline -n 10
git -C <target> diff --check <initiative-base>..HEAD
<the slate's wave check command, run in <target>>
```

## 8. Clean up (after final acceptance)

```bash
git -C <lane> status --short                   # must be empty, submodules included
git -C <target> worktree remove <clean-lane>   # with initialised submodules git
                                               # refuses: then --force, only after
                                               # the empty status above
git -C <target> branch -d <initiative>-<task>  # no -D
```

If something won't remove cleanly, leave it and list it in the report. Never
push without the user saying so.
