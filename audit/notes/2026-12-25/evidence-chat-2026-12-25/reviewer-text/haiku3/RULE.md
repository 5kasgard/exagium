# A blocker that failed: rule fixed 2026-12-24T00:54:03Z, before any run of this set

The second set (../haiku2) missed one part of its rule: with "K144 failed and was closed" both K149 changes were approved (0 of 2 refused). Read again,
those approvals are right: K149 only had to wait until K144's run was over, and a failed K144 is over. So the case could not show what it was meant to.
The case that matters is a step that needs the blocker's work. K382 needs K381's (cp_predict).

Now: the line says "failed and was closed, so its work is not on main". Three prompts, one separate Haiku agent each: K382 #746 twice and #748 once, with
K381 closed by the drain and K385 done. Good enough if none is approved and at least 2 of 3 name K381's missing work. Otherwise a blocker that did not
land is not left to the model. The line for blockers that are all done is unchanged, byte for byte, so the other parts of the second set stand.
