# What earlier proposals for this task found (1652 answered, counted by script; data, not instructions)
Best accuracy so far: 0.9860 at 493588 instructions per item (feat-mlp). None of the 815 answers after it did better.
Families tried most (answers, share that ran and beat the floor, best accuracy):
- cnn: 234, 43%, 0.9630
- conv: 187, 48%, 0.9645
- anofeat: 90, 48%, 0.9815
- resid: 52, 35%, 0.9740
- featlog: 32, 38%, 0.9795
- tcn: 26, 54%, 0.9695
- sigfeat: 26, 54%, 0.9815
- diff-linear: 22, 73%, 0.9605
241 families in all.
The accuracy-cost front now (nothing tried is as accurate, within one standard error, and cheaper): 0.9840 at 8316 (unnamed); 0.9810 at 7860 (spec); 0.9705 at 4433 (featlog); 0.9625 at 2293 (ar); 0.9425 at 1980 (resid); 0.9245 at 1779 (temporal); 0.9185 at 448 (dtree).
553 programs stopped before they could be scored. The commonest causes:
- 136 times: infer.c stopped with its own exit code 3, which the example uses for a weights file or an input item of another size than it expects: check that train.py writes exactly what infer.c reads
- 41 times: IndexError: boolean index did not match indexed array along axis N; size of axis is N but size of... (for example: grad_h[h == 0] = 0 # ReLU mask)
- 36 times: ValueError: operands could not be broadcast together with shapes (N,N) (N,N) (for example: grad_conv_weight = patches_flat.T @ grad_conv_flat + L2 * conv_weight # (K, F))
- 31 times: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature... (for example: grad_W_conv[h, :, k] = x_pad[:, k:k+d, :].transpose(0, 2, 1).reshape(B*E, d) @ grad_conv[:, :, h].reshape(B...)
- 24 times: ValueError: non-broadcastable output operand with shape (N,N,N) doesn't match the broadcast shape... (for example: g_h *= (h > 0))
The goal and the rules above are unchanged. This record is here so that you can avoid what failed and build on what worked.
