# Fallback reviewer evaluation (2027-01-01)

Question: when gpt has not answered a review within about 2 hours, can a free model from another company stand in
for it in the evidence gate (gate/evidence_merge.py)? The owner asked for this fallback on 2027-01-01.

- Set: 27 past pull request heads on which gpt gave a clear verdict in Forge Mail (10 PASS, 17 FIX-FIRST). 7 have a diff
  over the fallback's 60,000-character limit and get no fallback review, so 20 prompts remain (8 PASS, 12 FIX-FIRST).
- Prompt: gate/fallback_prompt.py, the exact prompt the live fallback sends; diff from GitHub's compare of the PR's base
  and that head.
- Engines: free pools only, through review.yml.
- The measure that matters most is false PASS: the model passes a head gpt blocked. Agreement on PASS matters less,
  because the gate also needs the agent check and green CI, and a wrong FIX-FIRST only delays.

## Results (review.yml runs on branch claude/fallback-review, replies on router-runs under reviews/<run>/; results.json)

| gpt's verdict | heads | Nemotron 3 Ultra (NVIDIA) PASS | Llama 4 Scout (Meta) PASS | both PASS |
|---|---|---|---|---|
| FIX-FIRST | 12 | 6 | 7 | 3 |
| PASS | 8 | 5 (1 no answer) | 6 | 3 (1 no answer) |

- OpenRouter's free Nemotron 3.5 Super answered 4 of 20 (it ran out of tokens while reasoning). Groq's gpt-oss-120b answered
  4 of 20 (its free tier allows 8,000 tokens a minute, less than most of these prompts). Neither can carry the role today.
- One free model alone passed half the heads gpt blocked. Requiring two companies' models to both pass cuts that to 3 of
  12, and passes 3 of the 7 good heads that got two answers.
- What follows for the fallback: a fresh request to the silent reviewer comes first, because the 2027-01-01 stall was
  mail held back, not an absent reviewer. The stand-in is the two-company rule, and only at the gate's merge level
  (experiment modules). The tier already merges these same files on one Nemotron verdict, so the stand-in, together with
  the agent check and CI, asks for more than those files get today. gpt's later verdict outranks it and flags a merge.
