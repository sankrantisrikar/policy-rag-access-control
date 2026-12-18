---
doc_id: ENG-005
title: Deployment and Release Process
department: engineering
allowed_roles: engineer
---
Services deploy through the shared pipeline. Each deploy first goes to a canary that receives 10 percent of traffic for 30 minutes. If error rates stay normal, the pipeline rolls out to the rest of the fleet.

There is a deploy freeze every Friday after 14:00 and during the last two weeks of December. Only fixes for active incidents ship during a freeze, with approval from the on-call engineering manager.

Roll back first and investigate second. Any engineer on the owning team can trigger a rollback from the pipeline page.
