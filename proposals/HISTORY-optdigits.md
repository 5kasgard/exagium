# What earlier proposals for this task found (1899 answered, counted by script; data, not instructions)
Best accuracy so far: 0.9916 at 1646822 instructions per item (krr). None of the 154 answers after it did better.
Families tried most (answers, share that ran and beat the floor, best accuracy):
- mlp: 381, 97%, 0.9874
- poly: 148, 89%, 0.9895
- proto: 118, 93%, 0.9759
- lvq: 81, 89%, 0.9780
- rf: 63, 41%, 0.9791
- lda: 62, 79%, 0.9603
- mlp-tuned: 56, 95%, 0.9864
- rff: 56, 54%, 0.9822
210 families in all.
The accuracy-cost front now (nothing tried is as accurate, within one standard error, and cheaper): 0.9854 at 6333 (mlp); 0.9529 at 1396 (rf); 0.9153 at 1305 (forest); 0.8828 at 528 (dtree); 0.1925 at 486 (dtree).
306 programs stopped before they could be scored. The commonest causes:
- 51 times: infer.c stopped with its own exit code 3, which the example uses for a weights file or an input item of another size than it expects: check that train.py writes exactly what infer.c reads
- 19 times: W[np.arange(d), X.T] with X of shape (n, d): the two index arrays do not broadcast. Write W[np.arange(d)[:, None], X.T], which has shape (d, n, ...): the d inputs are axis 0, so sum over axis 0
- 18 times: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature... (for example: T_list.append((E.astype(np.float32) @ W).astype(np.float32)))
- 17 times: the format string of struct.pack names another number of fields than it is given
- 16 times: ValueError: operands could not be broadcast together with shapes (N,N) (N,N) (for example: grad_Vc = X.T @ (gc[:, None] * S) - (X * X).T @ (gc[:, None] * Vc))
The goal and the rules above are unchanged. This record is here so that you can avoid what failed and build on what worked.
