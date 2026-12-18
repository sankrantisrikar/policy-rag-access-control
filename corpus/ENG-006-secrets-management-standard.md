---
doc_id: ENG-006
title: Secrets Management Standard
department: engineering
allowed_roles: engineer
---
Store API keys, database passwords and signing keys only in the company secrets vault. Never commit a secret to a repository, paste it in chat, or keep it in a local notes file.

Rotate service credentials every 90 days. Rotate immediately if a secret may have been exposed. The repository scanner blocks commits that look like they contain a secret.

If you find an exposed secret, revoke it first. Then open a Severity 2 incident and tell the security team.
