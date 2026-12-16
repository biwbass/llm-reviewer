# CLAUDE.md

## GitHub

- **Track all work on the Homelab board** (GitHub project 1, owner
  `biwbass`). Filing these issues and updating their cards is pre-approved.
  - **Before starting a task,** find its issue (`gh issue list --search`) or
    open one, add it to the board (`gh project item-add 1 --owner biwbass
    --url <issue>`) and set Status to In Progress.
  - **Link the PR** to the issue with `Closes #N` (`Closes
    biwbass/<repo>#N` across repos).
  - **Keep Status current** (`gh project item-edit`): Blocked while waiting
    on the user, a hand step or another issue, with a comment saying why;
    Done once the PR merges. Comment on the issue when the plan changes.
  - **Anything that comes up during work** (a bug, a follow-up, an
    improvement) gets its own issue on the board, in Backlog.
  - Questions and read-only checks need no issue.
- **Ask before filing other issues or posting comments.**
- **Never merge a PR** without the user's go-ahead.
