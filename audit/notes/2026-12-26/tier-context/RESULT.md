# Result (2026-12-26): does_not_help. The checker keeps seeing the diff alone.

| 30 changes: 18 good, 12 bad by the separate reading | Good approved | Bad approved |
|---|---|---|
| Live tier, as it happened | 8 | 0 |
| Same text again (stand-in) | 13 | 0 |
| With the files | 14 | 2 |
| Files only after a refusal | 15 | 2 |

The rule (`PLAN.md`) asked for at least 3 more good changes and at most 1 more bad one: files give +1 and +2, the cascade +2 and +2. Answers: `answers.json`.

**Seen on the way:** 10 of the 22 changes the live tier refused were good by the separate reading. The job text it sees is cut at 1,500 characters; only 1 of the 30
was longer, so that is not the cause. Asked again with the plain diff, the stand-in approved 6 of the 10 and none of the 12 bad ones. Exploratory: another setting, one reader,
two jobs appear twice. `PLAN-second-look.md` tests it live.
