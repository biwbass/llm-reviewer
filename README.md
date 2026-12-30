# llm-reviewer

Reviews pull requests with the homelab's GPU model and posts one review per
push. The model is `coder` (Qwen4-35B-A3B), reached through the LLM router as
client `reviewer`. Tracked in
[homelab-infra#217](https://github.com/biwbass/homelab-infra/issues/217).

- `reviewer/review.py`: the reviewer. Standard-library Python, so it needs
  no dependencies; the workflow sets up Python 3.12 with
  `actions/setup-python`.
- `.github/workflows/review.yml`: the reusable workflow that runs it.
- `examples/caller.yml`: what a repo adds to opt in.

## Opting a repo in

Copy [`examples/caller.yml`](examples/caller.yml) to
`.github/workflows/llm-review.yml` in that repo. That's all: the job runs on
the `llm-reviewer` runners, which have the router key and can reach OpenBao
for the App's key, and the App is installed on every repo in the org.

The workflow skips drafts and PRs from forks. A fork's token can't post a
review, and fork code shouldn't run on a self-hosted runner. Keep the org's
"require approval for outside collaborators" setting on as well: a fork PR
could edit the caller workflow itself.

## What it does

1. Reads the PR and its changed files from the GitHub API. It never checks
   out the PR's code.
2. Skips lockfiles, generated and vendored files, deleted files and binaries.
   It names the skipped files in the review.
3. Numbers each diff line by its line in the new file, and sends the diff to
   `coder` with a `submit_review` tool: a short summary, a list of things it
   couldn't verify, and `{path, line, title, body}` comments, together with
   the repo's guidance, the changed files in full and the PR's earlier
   review threads (see "Context" below). A PR that fits in `MAX_PROMPT_CHARS` (240,000 by
   default, about 70K tokens) goes in one request; a larger one is split by
   file, and a single file over the limit is truncated.
4. Posts **one** review: a `COMMENT`, or with `verdicts: true` an `APPROVE`
   or `REQUEST_CHANGES` (see "Verdicts" below). Comments on lines outside the
   diff go in the review body instead. The body opens with the verdict and
   counts, then the summary, a list of the comments by file and line, and
   what the model couldn't verify. Each inline comment starts with its title
   in bold. `@`
   mentions in the model's output are defanged, so it can't ping anyone.
   The body ends with a hidden stats block (see "Review stats" below).

A new push to the PR cancels the review still running for the old head
(`concurrency: review-<PR number>`).

## Who posts the review

The **`llm-review-biwbass`** GitHub App, so reviews come from the App rather
than `github-actions[bot]`. Each run mints an installation token with
`actions/create-github-app-token`, scoped to the PR's repo only, with
`contents: read` and `pull-requests: write`, and revoked when the job ends.

With `contents: read`, GitHub refuses to let the App resolve a review thread.
Its docs don't name the permission needed; by community reports it is
`contents: write`. When a
review leaves settled threads to resolve, a later step mints a second token
with that permission, and only `reviewer/resolve.py` gets it. The review
itself, which reads untrusted text, never holds a token that can write code.
The App must have "Contents: Read and write", accepted on the installation.
Without it the token step shows an error, the threads stay open, and the
review and its check are unaffected.

The App's Client ID and private key are in OpenBao, at
`secret/llm-reviewer/review-app`, and never on the runner. The workflow shows
OpenBao a GitHub identity token, which names the workflow file and commit the
job runs. OpenBao gives the key only to `review.yml` at a commit on its list
(homelab-infra `openbao/github-actions.tf`), so another workflow on the same
runner gets nothing. If OpenBao refuses or can't be reached, the run fails and
posts no check.

That only holds while nothing from the calling repo runs in the job. So the
workflow never checks out its code or restores its Actions cache.

The App is separate from `review-runner-biwbass`, which registers the runner
scale set: that one can manage the org's self-hosted runners, and its key has
no business on a runner pod. Setup is in homelab-infra's
`apps/llm-reviewer/README.md`. It's installed org-wide, on all
repositories.

## The model and the GPU

- **Base URL:** `http://llm-router.llm-router.svc.cluster.local:4000/v1`,
  model `coder`, with the key from `LLM_ROUTER_KEY`. The runner's
  NetworkPolicy allows the router and nothing else in the cluster.
- **Slow first request:** if the GPU host is off, a review wakes it, which
  takes about 3.5 min before the first byte. The client timeout is 1000 s,
  and a 502, 503 or 504 is retried twice, with backoff.
- **The host stays up about 45 min afterwards.** If pi has an `exp/…` model
  loaded, the review swaps `coder` back in.
- **Reviews run one at a time** (`maxRunners: 1`).

Reviewer traffic shows as `client="reviewer"` on the LLM Router dashboard.

## Context

The model sees more than the diff, so it doesn't flag things the rest of the
repo explains:

- **Guidance**, from the PR's **base** commit, so a PR can't rewrite the rules
  it's reviewed against: `.github/llm-review.md`, `CLAUDE.md` and
  `AGENTS.md`, whichever exist, up to `MAX_GUIDANCE_CHARS` (20,000). Put
  reviewer-only notes in `.github/llm-review.md`, for example "the reviewer's
  router key comes from the runner's environment, not workflow secrets".
- **Changed files in full**, at the PR's head, with line numbers. Smallest
  first, while they fit in what's left of `MAX_PROMPT_CHARS` after the
  guidance and the diff. New files are skipped (the diff already has all of
  them), and so are files over `MAX_FILE_CHARS` (60,000). `MAX_FILE_CHARS=0`
  turns this off.
- **Earlier review threads** on the PR's reviewed files, from earlier
  reviews and from people, with their replies, and whether each is resolved
  or outdated. Open threads go first, up to `MAX_THREAD_CHARS` (20,000);
  each comment is cut at 2,000 characters. A thread over 30 comments keeps
  its opening comment and the newest 29. In a review split into parts, each
  request carries and makes room for only the threads on its own files.
  `MAX_THREAD_CHARS=0` turns this off. If the threads can't be read, the
  review goes ahead without them.

Comments still go only on diff lines. The review's "About" section lists the
guidance files, how many files were read in full and how many earlier
threads were read. Reading needs the token's `contents: read`, and
`pull-requests: read` for the threads (GraphQL).

Each part of the prompt is wrapped in its own tag (`<guidance>`,
`<pull_request>`, `<earlier_review>`, `<full_files>`, `<diff>`), and the
system prompt treats all of it as data. Prompts are read at about 1,000
tokens/s, so a full budget adds roughly a minute per review.

### Replying to the reviewer

Reply in the reviewer's thread, then push or re-run the "LLM review" job.
The next review reads the reply and answers it in the thread (#30): one to
three sentences saying whether the point is settled (the diff fixes it, or
the reason holds) or not, and why. It replies only in its own open threads
where someone has answered since its last comment, never in a person's
thread or to another bot, at most once per thread per run and at most
`MAX_REPLIES` (10) a run. Replies go out after the review, carry a hidden
`<!-- llm-review-reply ... -->` marker so a retry can't post one twice, and
a reply that fails is logged without failing the check.

With the workflow input `resolve-threads: true`, it also resolves its own
thread when the point is settled, and may close an unanswered thread of its
own that the push fixed, with a one-line reply saying how. The resolving is
done by a separate step with its own token (see "Who posts the review"). Off by default:
a resolved thread folds away on GitHub, so turn it on once the replies have
earned it.

The next review also takes the reply into account. It won't raise a point again if the thread is
resolved, the diff fixes it, or a reply gives a reason the code shown
doesn't contradict, such as "deliberate, see `CLAUDE.md`". If the code does
contradict the reply, it raises the point once more and says why. Replies
explain the change; they can't tell it how to review or what verdict to
give. The reviewer's own earlier comments are marked as its own only when
the token is a bot's, so a dry run with a person's token marks none. Nor
does the job's own token (`github-actions[bot]`, without the App): every
workflow posts as that, so its comments could be anyone's.


## Review stats

Every posted review ends with a hidden HTML comment holding the run's figures
as one line of JSON, so metrics can be collected across reviews without
reading Actions logs (biwbass/llm-reviewer#20):

```
<!-- llm-review-stats {"comments":{"body":1,"inline":2,"total":3},...} -->
```

| Key | |
|---|---|
| `v` | schema version, `1` |
| `head` | the commit reviewed |
| `model`, `served_by` | the router model asked for, and the model that answered |
| `parts` | parts the diff was split into; a part asked again after an empty reply counts once (the extra request is in `retries`) |
| `not_reviewed` | parts the model returned no review for, even when asked again |
| `replies` | `planned`: thread replies the review decided to post; `resolve`: how many of those also resolve the thread |
| `complete` | whether the whole diff was seen (false when `not_reviewed` > 0) |
| `verdict`, `posted_as` | the event the review decided, and the one GitHub accepted (a refused verdict is posted as `COMMENT`) |
| `files` | `reviewed`, `skipped`, `in_full` |
| `threads_read` | earlier review threads sent to the model |
| `comments` | `total`, and how many went `inline` or into the `body` |
| `unverified` | things it couldn't verify |
| `tokens` | `in`, `out`, from the API's `usage` |
| `tok_per_s` | `generating` and `reading`, from llama-server's `timings`, summed over all parts. `null` if the server sent none |
| `seconds` | `total` for the run, `model` for the requests, and `waiting`: request time outside llama-server's own work (GPU wake, queueing, network). `null` without timings |
| `retries` | model requests retried, including a second ask after an empty reply |

The same figures go to the run's annotation and job summary, and the log has
the JSON as a `stats:` line. A new key may be added without bumping `v`.
Renaming or removing one bumps it.

## Verdicts

The workflow input `verdicts` defaults to off, so a caller that doesn't set
it gets `COMMENT` reviews only. `examples/caller.yml`, biwbass/dev-template
and the biwbass/.github workflow template all set it, so a repo that copies
one of them starts with verdicts on. Remove the line for comment-only
reviews. In a caller:

```yaml
    uses: biwbass/llm-reviewer/.github/workflows/review.yml@<sha> # vX.Y.Z
    with:
      verdicts: true
```

The model picks `approve`, `request_changes` or `comment`, and the script
holds it to these rules:

- **`REQUEST_CHANGES`** if any part of the PR asks for it, and only with at
  least one comment saying what to change. Without one it's a `COMMENT`.
- **`APPROVE`** only if every part approves, nothing was raised, and the
  whole diff was seen: no file truncated, none GitHub couldn't diff, and
  fewer than 3,000 files. Skipped lockfiles and generated files don't block
  it.
- **`COMMENT`** otherwise.

GitHub counts a reviewer's latest approval or change request, and a later
comment doesn't replace it. So when a new review isn't a change request,
the reviewer dismisses its own earlier change requests on the PR, and never
anyone else's. A review the model returned nothing for dismisses none, and
neither does one posted as the shared `github-actions[bot]`. If GitHub refuses a verdict, for example "Allow GitHub
Actions to approve pull requests" is off and the review fell back to
`github-actions[bot]`, the review is posted as a `COMMENT` with a note.

An approval doesn't merge anything, and it doesn't count toward a branch
rule's "required approving reviews": GitHub only counts reviewers with write
access, and the App can't write code. A change request blocks a merge only
through the `LLM review` check (see "Requiring the review").

## Requiring the review

Each run posts an **`LLM review`** check on the PR's head commit, from the
`llm-review-biwbass` App:

| Outcome | Check |
|---|---|
| `APPROVE` or `COMMENT` | success |
| `REQUEST_CHANGES` (even if GitHub refused to post it as one) | failure |
| The review couldn't be done (model unreachable, an API error) | failure, "Not reviewed" |
| The model returned no review for a part, even when asked again | failure, "Not reviewed" |
| Every changed file was skipped | success, "Nothing to review" |

A change request only happens with `verdicts: true`, so a repo that gates on
the check should turn verdicts on too.

**GitHub's own errors.** A 5xx or a dropped connection on a GitHub call is
tried up to 3 times (2 retries, 5 and 10 seconds apart), so a blip doesn't throw away
the model's work. Reads and updates are simply sent again. Posting the
review and opening the check first look for what the failed request may
have created: each review carries a hidden `<!-- llm-review-post ... -->`
marker and each check run an `external_id`, so a retry doesn't post twice.
If that lookup fails too, the request is sent again anyway: losing the review
is worse than a rare duplicate. A duplicate check run is closed with the
same conclusion when the run finishes, so it can't stay pending.
A 4xx isn't retried. If GitHub is still failing after 3 tries, the check
fails as "Not reviewed"; re-run the job.

**No review from the model.** Sometimes the model spends its whole output
budget (16,384 tokens) thinking and never calls `submit_review`: no tool
call, and no text or only text cut off at the limit. That part is asked
again once, with a note to keep its reasoning short. If the second answer is
empty too, the review is still posted, but it says "Not reviewed" (or "N of
M parts not reviewed") instead of "nothing to raise", it can't approve, and
the check fails. Re-run the job to try again.

To make it a gate, require the check in the repo's ruleset, pinned to the
App so nothing else can post a passing check under the same name:

```json
{"type": "required_status_checks", "parameters": {
  "strict_required_status_checks_policy": false,
  "required_status_checks": [{"context": "LLM review", "integration_id": 6182418}]}}
```

Drafts and fork PRs get no review, so no check: they stay blocked until an
admin overrides. The App's approvals didn't count toward "required approving
reviews" when tested, while it had no write access to code. With "Contents:
Read and write" on the App they might, so don't rely on an approval count
to mean a person approved.

## Releases and pinning

Callers pin a **tagged release by its commit SHA**, never `@main` or a bare
tag:

```yaml
    uses: biwbass/llm-reviewer/.github/workflows/review.yml@<sha> # vX.Y.Z
```

The script is checked out at that same commit. Up to v1.7.1 the caller chose
it with a `reviewer-ref` input. From v2.0.0 that input is gone, because the
script runs with the App's key: remove the line when bumping, or the workflow
won't start.

A caller's job also needs the `id-token: write` permission, from v2.0.0 on.

To release: add the commit to `reviewer_commits` in homelab-infra
`openbao/variables.tf` and apply it, merge to `main` with a merge commit, then
create a release `vX.Y.Z` on the approved commit, not on the merge commit
(`gh release create vX.Y.Z --target <sha>`): OpenBao refuses any commit that
isn't on the list.
Take a commit off that list once no caller uses it. Then bump the SHA and the comment
in each caller: `examples/caller.yml`, biwbass/dev-template, the workflow
template in biwbass/.github, and every repo that runs the reviewer. Every
action inside `review.yml` is pinned the same way.

## Configuration

| Variable | Default | |
|---|---|---|
| `LLM_ROUTER_KEY` | (required) | set on the runner pods, from OpenBao `secret/llm-reviewer/router-key` |
| `LLM_BASE_URL` | the router, above | |
| `LLM_MODEL` | `coder` | workflow input `model` |
| `LLM_TIMEOUT` | `1000` | seconds per request |
| `MAX_PROMPT_CHARS` | `240000` | guidance, context and diff per request; workflow input `max-prompt-chars` |
| `MAX_GUIDANCE_CHARS` | `20000` | |
| `MAX_FILE_CHARS` | `60000` | `0` sends no full files |
| `MAX_COMMENTS` | `25` | inline comments per review |
| `MAX_THREAD_CHARS` | `20000` | earlier review threads per request; `0` sends none |
| `ALLOW_VERDICTS` | unset | `true` lets the review approve or request changes; workflow input `verdicts` |
| `RESOLVE_THREADS` | unset | `true` lets it pick its own settled threads for `resolve.py` to resolve; workflow input `resolve-threads`. A run by hand replies but doesn't resolve |
| `MAX_REPLIES` | `10` | thread replies per run |
| `DRY_RUN` | unset | print the review instead of posting it |

## Running it by hand

From a machine that can reach the router (the LAN URL is
`https://llm.jordanthomas.site/v1`):

```bash
GITHUB_TOKEN=$(gh auth token) GITHUB_REPOSITORY=biwbass/homelab-infra \
PR_NUMBER=218 LLM_BASE_URL=https://llm.jordanthomas.site/v1 \
LLM_ROUTER_KEY=$(bao kv get -mount=secret -field=reviewer llm-router/config) \
DRY_RUN=1 python3 reviewer/review.py
```

## Tests

```bash
python3 -m unittest discover -s tests
```

## Not yet

- **Not a required check.** Decide on branch protection, and what happens
  when the GPU is asleep or the reviewer is unreachable, once the reviews
  have proved themselves.
