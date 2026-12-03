```hypothesis
Family: label-n4r (neural 4-gram with residual skip). It uses shared+positional embeddings for the last 4 context bytes, a ReLU hidden layer (64 units), and a direct linear skip from the concatenated embeddings to the output. This captures local n-gram statistics efficiently while the skip connection preserves linear separability. The model is tiny (~23k params) and inference is ~20k FLOPs/item. If dev accuracy is not above 0.52, the hypothesis fails.
```

```python
"""label-n4r: neural 4-gram with residual skip.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: shared embeddings (65xE) + positional embeddings (4xE) for last 4 bytes.
Concat -> 4E. Hidden: 4E -> H (ReLU). Output: H -> 65. Skip: 4E -> 65. Logits = output + skip.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=100. Tuning on last 20% of train, then retrain on all.
Weight file: magic 0x4E345231, E, H, C=65, ctx=4; then float32 arrays in order:
shared_emb[C,E], pos_emb[4,E], W_hidden[4E,H], b_hidden[H], W_out[H,C], b_out[C], W_skip[4E,C], b_skip[C]."""
import json, math, struct, sys

import numpy as np

E = 32
H = 64
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(rng, C=65):
    # shared_emb: (C, E)
    shared_emb = rng.normal(0, 1.0/math.sqrt(E), (C, E)).astype(np.float32)
    # pos_emb: (4, E)
    pos_emb = rng.normal(0, 1.0/math.sqrt(E), (4, E)).astype(np.float32)
    # W_hidden: (4E, H) He init
    W_hidden = rng.normal(0, math.sqrt(2.0/(4*E)), (4*E, H)).astype(np.float32)
    b_hidden = np.zeros(H, np.float32)
    # W_out: (H, C) He init
    W_out = rng.normal(0, math.sqrt(2.0/H), (H, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    # W_skip: (4E, C) Xavier
    W_skip = rng.normal(0, 1.0/math.sqrt(4*E), (4*E, C)).astype(np.float32)
    b_skip = np.zeros(C, np.float32)
    return [shared_emb, pos_emb, W_hidden, b_hidden, W_out, b_out, W_skip, b_skip]

def forward(params, idx_batch):
    # idx_batch: (B, 4) int64
    shared_emb, pos_emb, W_hidden, b_hidden, W_out, b_out, W_skip, b_skip = params
    B = idx_batch.shape[0]
    # embeddings: (B, 4, E)
    emb = shared_emb[idx_batch] + pos_emb[None, :, :]  # (B,4,E)
    x = emb.reshape(B, 4*E)  # (B, 4E)
    # hidden
    pre_h = x @ W_hidden + b_hidden  # (B, H)
    h = np.maximum(pre_h, 0)
    # output
    out = h @ W_out + b_out  # (B, C)
    # skip
    skip = x @ W_skip + b_skip  # (B, C)
    logits = out + skip
    return logits, h, x, pre_h, emb

def loss_and_grad(params, idx_batch, y_batch):
    logits, h, x, pre_h, emb = forward(params, idx_batch)
    B = idx_batch.shape[0]
    # softmax cross-entropy gradient
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y_batch] -= 1.0
    dlogits = probs / B  # (B, C)
    # gradients
    shared_emb, pos_emb, W_hidden, b_hidden, W_out, b_out, W_skip, b_skip = params
    # output branch
    dW_out = h.T @ dlogits
    db_out = dlogits.sum(axis=0)
    dh = dlogits @ W_out.T
    # skip branch
    dW_skip = x.T @ dlogits
    db_skip = dlogits.sum(axis=0)
    dx = dlogits @ W_skip.T
    # hidden layer
    dh_pre = dh * (pre_h > 0)
    dW_hidden = x.T @ dh_pre
    db_hidden = dh_pre.sum(axis=0)
    dx += dh_pre @ W_hidden.T
    # embeddings
    # dx is (B, 4E) -> split to (B,4,E)
    dx_emb = dx.reshape(B, 4, E)
    dshared_emb = np.zeros_like(shared_emb)
    dpos_emb = np.zeros_like(pos_emb)
    for p in range(4):
        idx_p = idx_batch[:, p]
        np.add.at(dshared_emb, idx_p, dx_emb[:, p, :])
        dpos_emb[p] += dx_emb[:, p, :].sum(axis=0)
    # L2 regularization gradients
    dW_hidden += L2 * W_hidden
    dW_out += L2 * W_out
    dW_skip += L2 * W_skip
    return [dshared_emb, dpos_emb, dW_hidden, db_hidden, dW_out, db_out, dW_skip, db_skip]

def accuracy(params, X_idx, y):
    # X_idx: (N, 4) int64, y: (N,) int64
    logits, _, _, _, _ = forward(params, X_idx)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # use last 4 bytes
    X_idx = X[:, -4:].astype(np.int64)
    N = X_idx.shape[0]
    # split for tuning
    val_size = int(N * VAL_FRAC)
    train_idx = np.arange(N - val_size)
    val_idx = np.arange(N - val_size, N)
    X_train, y_train = X_idx[train_idx], y[train_idx]
    X_val, y_val = X_idx[val_idx], y[val_idx]
    rng = np.random.default_rng(SEED)
    params = init_params(rng, C)
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val = -1
    best_params = None
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            grads = loss_and_grad(params, xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = accuracy(params, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    # retrain on all data with best params as initialization
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_idx[idx], y[idx]
            grads = loss_and_grad(params, xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # write weights
    shared_emb, pos_emb, W_hidden, b_hidden, W_out, b_out, W_skip, b_skip = params
    out = struct.pack("<5I", 0x4E345231, E, H, C, 4)
    out += shared_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += W_hidden.astype("<f4").tobytes()
    out += b_hidden.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").to