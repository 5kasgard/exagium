```hypothesis
We propose a GRU-based sequence model (label-gru) that processes the 16‑byte context sequentially. A GRU with 128 hidden units and 64‑dimensional character embeddings can capture long‑range dependencies and contextual gating that n‑gram models miss. Trained with Adam (lr=3e‑3, L2=1e‑4) on 24k sequences, it should surpass the interpolated Kneser‑Ney baseline (0.5157 dev accuracy). If dev accuracy remains ≤0.5157, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (fixed, no tuning on held-out data)
E, H, C, L = 64, 128, 65, 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(V, E, H, C, rng):
    params = {}
    params['embed'] = rng.normal(0, 0.01, (V, E)).astype(np.float32)
    def xavier(in_dim, out_dim):
        return rng.uniform(-math.sqrt(6/in_dim), math.sqrt(6/in_dim), (in_dim, out_dim)).astype(np.float32)
    params['W_z'] = xavier(E, H); params['U_z'] = xavier(H, H); params['b_z'] = np.zeros(H, np.float32)
    params['W_r'] = xavier(E, H); params['U_r'] = xavier(H, H); params['b_r'] = np.zeros(H, np.float32)
    params['W_h'] = xavier(E, H); params['U_h'] = xavier(H, H); params['b_h'] = np.zeros(H, np.float32)
    params['W_out'] = xavier(H, C); params['b_out'] = np.zeros(C, np.float32)
    return params

def forward_backward(batch_x, batch_y, params, L2):
    B, T = batch_x.shape
    H = params['W_z'].shape[1]
    # Forward storage
    x_emb = []; h_prev_list = []; z_list = []; r_list = []; h_tilde_list = []; h_list = []
    z_pre_list = []; r_pre_list = []; h_pre_list = []
    h_prev = np.zeros((B, H), np.float32)
    for t in range(T):
        idx = batch_x[:, t]
        x_t = params['embed'][idx]
        x_emb.append(x_t); h_prev_list.append(h_prev.copy())
        z_pre = x_t @ params['W_z'] + h_prev @ params['U_z'] + params['b_z']
        r_pre = x_t @ params['W_r'] + h_prev @ params['U_r'] + params['b_r']
        z = 1.0 / (1.0 + np.exp(-z_pre))
        r = 1.0 / (1.0 + np.exp(-r_pre))
        h_pre = x_t @ params['W_h'] + (r * h_prev) @ params['U_h'] + params['b_h']
        h_tilde = np.tanh(h_pre)
        h = (1 - z) * h_prev + z * h_tilde
        z_list.append(z); r_list.append(r); h_tilde_list.append(h_tilde); h_list.append(h)
        z_pre_list.append(z_pre); r_pre_list.append(r_pre); h_pre_list.append(h_pre)
        h_prev = h
    h_T = h_prev
    # Output
    logits = h_T @ params['W_out'] + params['b_out']
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), batch_y] + 1e-12).mean()
    for name in ['W_z','U_z','W_r','U_r','W_h','U_h','W_out','embed']:
        loss += 0.5 * L2 * np.sum(params[name] ** 2)
    # Backward
    grads = {name: np.zeros_like(params[name]) for name in params}
    dlogits = probs.copy()
    dlogits[np.arange(B), batch_y] -= 1.0
    dlogits /= B
    grads['W_out'] += h_T.T @ dlogits + L2 * params['W_out']
    grads['b_out'] += dlogits.sum(axis=0)
    dh = dlogits @ params['W_out'].T
    for t in reversed(range(T)):
        x_t = x_emb[t]; h_prev = h_prev_list[t]
        z = z_list[t]; r = r_list[t]; h_tilde = h_tilde_list[t]
        z_pre = z_pre_list[t]; r_pre = r_pre_list[t]; h_pre = h_pre_list[t]
        dz = dh * (h_tilde - h_prev) * z * (1 - z)
        dh_tilde = dh * z * (1 - h_tilde * h_tilde)
        dh_pre = dh_tilde
        du = dh_pre @ params['U_h'].T
        dr = du * h_prev * r * (1 - r)
        dh_prev_from_hpre = du * r
        grads['W_h'] += x_t.T @ dh_pre + L2 * params['W_h']
        grads['U_h'] += (r * h_prev).T @ dh_pre + L2 * params['U_h']
        grads['b_h'] += dh_pre.sum(axis=0)
        dz_pre = dz
        grads['W_z'] += x_t.T @ dz_pre + L2 * params['W_z']
        grads['U_z'] += h_prev.T @ dz_pre + L2 * params['U_z']
        grads['b_z'] += dz_pre.sum(axis=0)
        dr_pre = dr
        grads['W_r'] += x_t.T @ dr_pre + L2 * params['W_r']
        grads['U_r'] += h_prev.T @ dr_pre + L2 * params['U_r']
        grads['b_r'] += dr_pre.sum(axis=0)
        dx = dz_pre @ params['W_z'].T + dr_pre @ params['W_r'].T + dh_pre @ params['W_h'].T
        dh_prev = dz_pre @ params['U_z'].T + dr_pre @ params['U_r'].T + dh_prev_from_hpre
        dh_prev += dh * (1 - z)
        np.add.at(grads['embed'], batch_x[:, t], dx)
        dh = dh_prev
    return loss, grads

def main():
    card = json.load(open(sys.argv[1]))
    # Build byte->class mapping from card's class_chars
    class_chars = card["class_chars"]
    byte_to_class = np.full(256, -1, dtype=np.int64)
    for i, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = i
    V = len(class_chars)  # 65
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    # Map to class indices
    X = byte_to_class[X_bytes]
    y = byte_to_class[y_bytes]
    assert np.all(X >= 0) and np.all(y >= 0), "Unexpected byte value"
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    params = init_params(V, E, H, C, rng)
    param_names = ['embed','W_z','U_z','b_z','W_r','U_r','b_r','W_h','U_h','b_h','W_out','b_out']
    param_list = [params[name] for name in param_names]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in param_list]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            bx, by = X[idx], y[idx]
            loss, grads_dict = forward_backward(bx, by, params, L2)
            grad_list = [grads