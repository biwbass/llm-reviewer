#!/usr/bin/env python3
"""Resolve the review threads that review.py found settled.

A separate step, because GitHub refuses to let the App resolve a thread with
only read access to the repo's contents. The review reads untrusted text, so its own
token stays read-only; this script gets the write token and does nothing but
resolve the threads it is given.

  GITHUB_TOKEN     token that may resolve them (contents: write)
  RESOLVE_THREADS  the thread ids, separated by spaces: review.py's `resolve`
                   step output

A thread that can't be resolved is a warning, never a failure: the review and
its reply are already posted.
"""

import os
import sys

import review

MUTATION = """
mutation($thread: ID!) {
  resolveReviewThread(input: {threadId: $thread}) { thread { id isResolved } }
}
"""


def main():
    threads = (os.environ.get("RESOLVE_THREADS") or "").split()
    if not threads:
        return
    if not os.environ.get("GITHUB_TOKEN"):
        sys.exit("missing environment: GITHUB_TOKEN")
    cfg = {"token": os.environ["GITHUB_TOKEN"]}
    resolved = 0
    for thread in threads:
        try:
            review.graphql(cfg, MUTATION, {"thread": thread}, idempotent=True)
            resolved += 1
        except (review.HTTPFailure, ValueError, OSError) as e:  # URLError, timeouts and resets are OSErrors
            review.annotate("warning", "LLM review thread not resolved", f"Couldn't resolve {thread}: {e}")
    review.log(f"{resolved} of {len(threads)} settled thread(s) resolved")


if __name__ == "__main__":
    main()
