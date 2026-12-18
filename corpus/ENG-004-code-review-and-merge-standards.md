---
doc_id: ENG-004
title: Code Review and Merge Standards
department: engineering
allowed_roles: engineer
---
Every change to a main branch needs a pull request. A pull request needs approval from at least 1 reviewer. Changes to payment, authentication or data deletion code need 2 reviewers, and one of them must be a code owner.

Aim to give a first review within 1 business day. Keep pull requests under 400 changed lines where you can. Automated tests and the linter must pass before merge.

Authors merge their own pull requests after approval. Do not approve your own change, and do not merge with failing checks.
