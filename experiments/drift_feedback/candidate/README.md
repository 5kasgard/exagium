# online-adaptive-logreg

Feedback-regulated online logistic regression for the existing labelled-feedback task contract. Same warm weights as online-logreg, plus one float64 error state initialized from last 200 train classifications. On each item, predict and flush, then read its key and update error with EWMA (beta .05). Learning rate is .05 + .35 * clip((error-.1)/.2,0,1). These constants were chosen on an internal training stream only. Requires binary label feedback and fixed-byte ordinal features; tested on drift (P3/K89), no claim for other tasks.

See `experiments/drift_feedback/README.md` for measured fresh-seed gain, failed rival families, direct C equivalence, local all-cut controls and limitations. This is a candidate for independent runner evaluation, not a deployed change.
