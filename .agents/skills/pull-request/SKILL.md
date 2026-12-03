---
name: pull-request
description: Use when writing or updating a pull request title and description in this repo.
---

# Pull requests

A squashed PR description becomes the commit body, so write it for someone reading
`git log` in two years. Anything that is only true while the review is open goes in
a comment instead.

## Title

One line, capitalised, imperative, under 60 characters. Say what the change does
rather than which files it touches.

## Description

Under 2000 characters, covering three things:

- **What changed.** One or two sentences.
- **Why.** The problem it solves. If there is an obvious alternative you rejected,
  name it and say why, since the reviewer will think of it too.
- **How it was checked.** The test, the sweep, the number of studies. If part of it
  is unverified, say so and say what would settle it.

Leave out file-by-file walkthroughs and anything that restates the diff.

## Use a comment for

Sweep tables, per-subject counts, commands and their output, notes on what to do
after merging, and anything that stops being true once the PR is merged.

## Before running gh

- Open as draft (`gh pr create --draft`). Only the author marks it ready.
- No patient data in the title, the description or a comment. Report counts and
  timings over the cohort, never a subject, a study or a local path. See AGENTS.md.
- Show the title and body in one fenced block and wait for a clear go-ahead.
  "Looks good" on its own is not one.