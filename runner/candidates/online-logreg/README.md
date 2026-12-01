# online-logreg (queue K99, for the labelled-feedback mode in runner/CONTRACT.md)
Reference online candidate for the drift task: static warm start in `train.py`, prequential SGD in `infer.c`
(predict item i, then read key i and update). Same learner as experiments/drift_online.py, which K89 scored 0.915.
