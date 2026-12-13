---
name: productivity-tools
description: Quick guide to driving the GitHub CLI (`gh`) from the agent with machine-friendly flags - JSON output, jq filters, no prompts, no pager, Markdown body files, exit codes. Use when reading or updating GitHub PRs, checks, runs, and issues.
compatibility: Prime Agent harness (bash, Python REPL). Needs `gh` 2.x logged in.
---

# Productivity tools: gh

```text
 you (Python REPL)
   |
   |  bash("gh ... --json a,b")
   v
 JSON text --> check exit_code --> json.loads --> filter in Python
   |
   +--> long text going OUT?  write a .md file --> --body-file
```

Rules of thumb:

- **Read freely. Write only when the user asked.** Creating, commenting,
  opening PRs, merging: these are visible to others.
- **Never prompt.** Set `GH_PROMPT_DISABLED=1` and `GH_PAGER=cat`.
- **Always ask for JSON.** Parse it in Python. Don't scrape the pretty output.
- **Never print tokens.** No `gh auth token`.

One-time setup in the REPL (env vars carry into every `bash()` call):

```python
import os, json
os.environ.update(GH_PROMPT_DISABLED="1", GH_PAGER="cat", NO_COLOR="1")

async def cli_json(cmd):
    r = await bash(cmd)
    if r.exit_code:
        raise RuntimeError(f"{cmd} -> exit {r.exit_code}\n{r.output}")
    return json.loads(r.output)
```

## gh

```text
 gh <thing> <verb> [ID] --json f1,f2 [--jq '<filter>']
     |                     |           |
     |                     |           +-- filter inside gh, no jq needed
     |                     +-- pick fields; run --json with no value to list them
     +-- pr | issue | run | repo | search | api
```

Run `gh` inside a work tree (`git -C` doesn't apply), or pass
`-R owner/repo`. A bare repo root is not a work tree: `cd` into `main/` or a
lane first.

Read:

```bash
gh pr list --json number,title,headRefName,author --limit 50
gh pr view 123 --json title,body,state,reviews,files,statusCheckRollup
gh pr diff 123 --name-only
gh pr checks 123 --json name,state,bucket          # bucket: pass/fail/pending
gh run list --branch my-branch --json databaseId,status,conclusion,name
gh run view <id> --log-failed                      # only the failing steps
gh issue list --json number,title,labels,state --limit 50
gh issue view 45 --json title,body,comments,labels,state
gh search prs "redaction" --repo owner/repo --json number,title,url
gh api repos/{owner}/{repo}/pulls/123/comments --paginate
```

Write (only when asked):

```bash
gh pr create --base main --head my-branch --title "..." --body-file /tmp/pr.md
gh pr comment 123 --body-file /tmp/c.md
gh pr review 123 --comment --body-file /tmp/r.md
gh issue comment 45 --body-file /tmp/c.md
```

Waiting on CI (if the repo has any):

```text
 gh pr checks 123 --watch   blocks until CI ends
   --> start it with bash() and end your turn; the harness tells you when
       it finishes. Don't sit in a blocking await.
```

Exit codes:

```text
 0 ok   1 failure (incl. API errors)   2 cancelled   4 auth needed
 8 `gh pr checks`: some checks still pending
```

No command for it? Use `gh api` (REST) or `gh api graphql -f query='...'`.

## Long text

Write Markdown from Python to a temp file, then point the flag at it. This
avoids shell quoting problems with backticks, quotes, and newlines.

```python
from pathlib import Path
Path("/tmp/body.md").write_text(body)
await bash("""gh pr comment 123 --body-file /tmp/body.md""")
```

`gh` also takes `-` to read the body from stdin.
