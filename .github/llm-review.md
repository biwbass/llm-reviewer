# Notes for the LLM reviewer

The reviewer ([biwbass/llm-reviewer](https://github.com/biwbass/llm-reviewer))
reads this file from the base branch.

## How this repo works

- This is the reviewer itself. `reviewer/review.py` is standard-library
  Python only; adding a third-party dependency is a design change, not a
  detail.
- `.github/workflows/review.yml` is a reusable workflow that other repos
  call pinned to a release SHA. Its inputs are an interface: renaming or removing one
  breaks every caller on merge.
- A PR here is reviewed by `main`'s version of the reviewer, not its own.
- Tests are offline (`tests/`), with fake GitHub and model endpoints.

## The reviewer's own workflow

- `.github/workflows/llm-review.yml` calls a reusable workflow in
  `biwbass/llm-reviewer` (this repo's `review.yml`, pinned to a release SHA).
- It needs no `secrets:` block: the router key is in the
  runner's environment, and the review App's key comes from OpenBao at run
  time, for which the caller grants `id-token: write`.
- It already skips drafts and PRs from forks.
- `main` requires its "LLM review" check, which fails only on a change
  request; admins can override.

## What's worth a comment

- Anything that could leak the router key or the App's private key into
  logs, outputs or the review (the key is masked line by line).
- A change to how verdicts or the "LLM review" check are decided that
  doesn't match the README.
- Untrusted text (the diff, PR description, repo files) reaching the
  prompt outside its tag, or treated as instructions.
- A new behaviour without an offline test.
