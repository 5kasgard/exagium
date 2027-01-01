<!-- cloudflare @cf/meta/llama-4-scout-17b-16e-instruct status=200 latency=3.47s -->

VERDICT PASS

1. The change introduces a check to only consider `proposals/<name>/result.json` as a proposal, and not files deeper down in the `proposals` directory. This is tested in the new `OnlyProposalResults` test class.

2. The test case `test_deeper_results_are_not_proposals` in `OnlyProposalResults` checks that a deeper `result.json` file is not considered a proposal.

3. The change also updates the `ingest_proposals` function in `build.py` to only consider `peritem.json` and `recovery.json` files that are direct children of the `proposals` directory.

4. The change seems to fix a bug where revisit results under `proposals/revisits/<proposal>/<attempt>/result.json` were being read as proposals.

5. The test case covers the scenario where a deeper `peritem.json` file is present and ensures it does not replace the proposal's own `peritem.json`.
