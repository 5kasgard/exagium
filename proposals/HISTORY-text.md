# What earlier proposals for this task found (1706 answered, counted by script; data, not instructions)
Best accuracy so far: 0.4998 at 40367 instructions per item (ngram). None of the 1087 answers after it did better.
Families tried most (answers, share that ran and beat the floor, best accuracy):
- embmlp: 424, 51%, 0.3723
- embed: 231, 74%, 0.3668
- gru: 94, 19%, 0.4197
- rnn: 73, 53%, 0.4203
- cnn: 65, 18%, 0.3670
- mlp: 62, 68%, 0.3583
- hashngram: 51, 37%, 0.3963
- ngram: 42, 50%, 0.4998
167 families in all.
The accuracy-cost front now (nothing tried is as accurate, within one standard error, and cheaper): 0.4998 at 40367 (ngram); 0.4527 at 3032 (linear); 0.4422 at 561 (ngram); 0.2687 at 435 (ngram).
759 programs stopped before they could be scored. The commonest causes:
- 88 times: W[np.arange(d), X.T] with X of shape (n, d): the two index arrays do not broadcast. Write W[np.arange(d)[:, None], X.T], which has shape (d, n, ...): the d inputs are axis 0, so sum over axis 0
- 76 times: records read with np.frombuffer are uint8 and stay uint8, so j * 256 + X[:, j] or h * 31 + b overflows. Convert once: X = X.astype(np.int64)
- 50 times: an input byte (0..255) used as an index into a table with one row per class (65). Tables for input bytes need 256 rows
- 49 times: IndexError: index N is out of bounds for axis N with size N (for example: emb_seq = emb[X_batch] # numpy advanced indexing: (B, d, D))
- 44 times: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature... (for example: a = z @ W1 + b1)
The goal and the rules above are unchanged. This record is here so that you can avoid what failed and build on what worked.
