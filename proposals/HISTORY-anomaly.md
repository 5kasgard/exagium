# What earlier proposals for this task found (2115 answered, counted by script; data, not instructions)
Best accuracy so far: 0.9880 at 51793 instructions per item (unnamed). None of the 353 answers after it did better.
Families tried most (answers, share that ran and beat the floor, best accuracy):
- cnn: 310, 45%, 0.9655
- conv: 235, 46%, 0.9645
- anofeat: 92, 47%, 0.9815
- resid: 53, 34%, 0.9740
- linear: 44, 61%, 0.9695
- featlog: 36, 44%, 0.9795
- tcn: 35, 49%, 0.9695
- diff-linear: 29, 72%, 0.9605
261 families in all.
The accuracy-cost front now (nothing tried is as accurate, within one standard error, and cheaper): 0.9880 at 51793 (unnamed); 0.9840 at 8316 (unnamed); 0.9785 at 7606 (unnamed); 0.9705 at 4433 (featlog); 0.9625 at 2293 (ar); 0.9425 at 1980 (resid); 0.9360 at 1491 (mlp); 0.9175 at 443 (dtree).
703 programs stopped before they could be scored. The commonest causes:
- 155 times: infer.c stopped with its own exit code 3, which the example uses for a weights file or an input item of another size than it expects: check that train.py writes exactly what infer.c reads
- 50 times: IndexError: boolean index did not match indexed array along axis N; size of axis is N but size of... (for example: grad_h[h == 0] = 0 # ReLU mask)
- 43 times: ValueError: non-broadcastable output operand with shape (N,N,N) doesn't match the broadcast shape... (for example: g_h *= (h > 0))
- 40 times: ValueError: operands could not be broadcast together with shapes (N,N) (N,N) (for example: grad_conv_weight = patches_flat.T @ grad_conv_flat + L2 * conv_weight # (K, F))
- 37 times: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature... (for example: grad_W_conv[h, :, k] = x_pad[:, k:k+d, :].transpose(0, 2, 1).reshape(B*E, d) @ grad_conv[:, :, h].reshape(B...)
The goal and the rules above are unchanged. This record is here so that you can avoid what failed and build on what worked.
