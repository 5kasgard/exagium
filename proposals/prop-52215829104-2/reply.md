```hypothesis
label-robustfeat: 11 robust per-window statistics (mean, std, median, MAD, max deviation,
half-window mean shift, half-window std shift, max/mean first difference, zero-crossing
rate and its half-window difference) fed to a logistic regression fit by deterministic
Newton iterations with balanced class weights; the decision threshold is chosen on the
card's tuning split (last 20% of train.in), then the model is refit on all of train.
Spikes, level shifts and frequency changes move these statistics far more than raw byte
means, so this should beat label-linear (~0.9595 dev) at a fraction of an MLP's cost.
Failure: dev accuracy below ~0.965 or per-item cost above label-linear