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
