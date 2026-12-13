# <Title> - requirements

```text
 Initiative: <initiative-id>
 Status:     Awaiting approval | Approved
 Updated:    <YYYY-MM-DD>
 Owner:      <user>
```

Written like a business analyst would write it. A product owner with no
coding background must understand every line.

- Talk about people, actions, outcomes, and rules of the business.
- No file names, functions, endpoints, tables, libraries, or architecture.
  The only exception is something the user made a hard constraint.
- If a line only makes sense to a developer, it belongs in plan.md.

## 1. The picture

Draw what the user or operator sees, before and after.

```text
 TODAY
 <actor> --> <action> --> <result>

 AFTER
 <actor> --> <action> --> <new result>
                |
                +--> <failure> --> <what they see>
```

Then two or three sentences: what problem this solves and why it matters.

## 2. Who is involved

```text
 <actor> -- can do --> <thing>        (needs <permission>)
 <actor> -- can't  --> <thing>
```

## 3. Requirements

One per block. Stable IDs. Each one must be testable from the outside.

### FR-001 - <short name>

<What must happen, in one or two sentences.>

Why: <only if it isn't obvious>

Done when:

- Given <start>, when <action>, then <what you can observe>.
- <edge case or "must not" case>

## 4. When things go wrong

```text
 F-001  <trigger> --> user sees <message/state> --> recovery: <retry/fix/none>
 F-002  <trigger> --> ...
```

## 5. Limits

Must (can't be traded away):

- <security / compatibility / rollout / platform limit>

Nice to have (can be traded):

- <preference>

## 6. Scope

```text
 IN                         OUT (non-goals)
 - <thing we do>            - <thing we won't do>
```

## 7. Assumptions

- <assumption> - based on <source> - if wrong: <impact>

## 8. Decisions made

- <question> -> <answer> (by <who>; we also considered <other options>)

## 9. Open questions

Nothing here may block acceptance. If something is open, say who answers it
and by when.

- <question> - <owner> - <when>

## 10. Approval

- Approved by: <name or pending>
- Date: <YYYY-MM-DD or pending>
