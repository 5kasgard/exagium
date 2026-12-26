# What earlier proposals for this task found (1690 answered, counted by script; data, not instructions)
Best accuracy so far: 0.8680 at 4367 instructions per item (fm). None of the 1341 answers after it did better.
Families tried most (answers, share that ran and beat the floor, best accuracy):
- fm: 755, 39%, 0.8680
- linear: 123, 41%, 0.8663
- emb: 118, 51%, 0.8675
- embmlp: 89, 38%, 0.8650
- mlp: 72, 88%, 0.8634
- tree: 60, 37%, 0.8566
- emb-linear: 33, 58%, 0.8655
- dtree: 23, 13%, 0.8558
82 families in all.
The accuracy-cost front now (nothing tried is as accurate, within one standard error, and cheaper): 0.8641 at 447 (gam); 0.8524 at 397 (unnamed); 0.8394 at 378 (tree); 0.7910 at 368 (tree).
847 programs stopped before they could be scored. The commonest causes:
- 335 times: W[np.arange(d), X.T] with X of shape (n, d): the two index arrays do not broadcast. Write W[np.arange(d)[:, None], X.T], which has shape (d, n, ...): the d inputs are axis 0, so sum over axis 0
- 57 times: ValueError: operands could not be broadcast together with shapes (N,N) (N,N) (for example: g_V = (z.T @ (grad[:, None] * zV) - z2.T @ (grad[:, None] * V)) / len(yy) + L2 * V)
- 53 times: IndexError: index N is out of bounds for axis N with size N (for example: emb_x = emb[xb] # (bs, d, E))
- 46 times: infer.c stopped with its own exit code 3, which the example uses for a weights file or an input item of another size than it expects: check that train.py writes exactly what infer.c reads
- 42 times: records read with np.frombuffer are uint8 and stay uint8, so j * 256 + X[:, j] or h * 31 + b overflows. Convert once: X = X.astype(np.int64)
The goal and the rules above are unchanged. This record is here so that you can avoid what failed and build on what worked.
