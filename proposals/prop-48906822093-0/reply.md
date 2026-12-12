```hypothesis
Family: label-stump (gradient boosted decision stumps). Each stump tests one pixel against a threshold and adds class-specific scores. Exploits ordinal pixel structure with monotonic splits; boosting captures feature interactions. At ~50 stumps, inference is ~1000 Ir/item (5x faster than label-linear) while matching or exceeding its 0.9613 accuracy. Failure: if pixel interactions require deeper trees, accuracy stalls below label-linear.
```
```python
"""label-stump: gradient boosted decision stumps for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Each stump: one feature, one threshold, per-class left/right scores.
Exported: int32 magic 0x5354554D, M, d, C; then M x (uint8 feat, uint8 thresh, float32 left[C], float32 right[C])."""
import json, struct, sys
import numpy as np

SEED = 1
LR = 0.1
MAX_ITER = 200
EARLY_STOP_ROUNDS = 10
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_boosting(X, y, d, C, max_iter, lr, val_X=None, val_y=None, early_stop_rounds=0):
    n = X.shape[0]
    Y = np.zeros((n, C), dtype=np.float32)
    Y[np.arange(n), y] = 1.0
    scores = np.zeros((n, C), dtype=np.float32)
    
    feats, threshs, lefts, rights = [], [], [], []
    
    if val_X is not None:
        n_val = val_X.shape[0]
        Y_val = np.zeros((n_val, C), dtype=np.float32)
        Y_val[np.arange(n_val), val_y] = 1.0
        val_scores = np.zeros((n_val, C), dtype=np.float32)
        best_val_loss = float('inf')
        best_iter = 0
        no_improve = 0
    
    for it in range(max_iter):
        max_s = scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        grads = (probs - Y) / n
        
        best_loss_red = -1.0
        best_feat = 0
        best_thresh = 0
        best_left = np.zeros(C, dtype=np.float32)
        best_right = np.zeros(C, dtype=np.float32)
        
        for feat in range(d):
            x_feat = X[:, feat]
            for thresh in range(16):
                left_mask = x_feat <= thresh
                right_mask = ~left_mask
                n_left = left_mask.sum()
                n_right = right_mask.sum()
                if n_left == 0 or n_right == 0:
                    continue
                left_grad = grads[left_mask].mean(axis=0)
                right_grad = grads[right_mask].mean(axis=0)
                before = (grads ** 2).sum()
                after = n_left * (left_grad ** 2).sum() + n_right * (right_grad ** 2).sum()
                loss_red = before - after
                if loss_red > best_loss_red:
                    best_loss_red = loss_red
                    best_feat = feat
                    best_thresh = thresh
                    best_left = -left_grad * lr
                    best_right = -right_grad * lr
        
        if best_loss_red <= 0:
            break
        
        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask
        scores[left_mask] += best_left
        scores[right_mask] += best_right
        
        feats.append(best_feat)
        threshs.append(best_thresh)
        lefts.append(best_left.copy())
        rights.append(best_right.copy())
        
        if val_X is not None:
            val_left_mask = val_X[:, best_feat] <= best_thresh
            val_scores[val_left_mask] += best_left
            val_scores[~val_left_mask] += best_right
            
            max_s_val = val_scores.max(axis=1, keepdims=True)
