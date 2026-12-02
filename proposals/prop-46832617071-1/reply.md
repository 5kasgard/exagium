```hypothesis
We propose a tuned one-hidden-layer ReLU MLP (family label-mlp-tune) that performs hyperparameter search (hidden size 32/64/128, learning rate 1e-3/3e-3, L2 1e-4/1e-5) on the tuning split (last 20% of train) and retrains on all data. The MLP can capture pairwise interactions between context positions that the linear model misses, and proper tuning should yield >0.3375 dev accuracy while keeping inference cost low (~10k instructions/item). If the best tuned model does not exceed label-linear accuracy, it would indicate that the linear model is near-optimal for this 16-byte context or that the MLP cannot be effectively tuned within the compute budget.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid
H_CHOICES = [32, 64, 128]
LR_CHOICES = [3e-3, 1e-3]
L2_CHOICES = [1e-4, 1e-5]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS_SEARCH = 30
MAX_EPOCHS_FULL = 100
BASE_SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fit_encoders(X, card):
    encoders = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            encoders.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            encoders.append(E)
    return encoders

def apply_encoders(X, encoders):
    parts = []
    for j, E in enumerate(encoders):
        parts.append(E[X[:, j]])
    return np.concatenate(parts, axis=1).astype(np.float32)

def train_model(Z_train, y_train, Z_val, y_val, H, LR, L2, epochs, seed):
    rng = np.random.default_rng(seed)
    n, k = Z_train.shape
    C = int(y_train.max() + 1)
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_train[idx], y_train[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    val_acc = None
    if Z_val is not None:
        if H:
            a = Z_val @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
        else:
            logits = Z_val @ W1 + b1
        pred = np.argmax(logits, axis=1)
        val_acc = (pred == y_val).mean()
    return params, val_acc

def save_weights(encoders, params, H, C, d, out_path):
    W1, b1 = params[0], params[1]
    off, T = 0, []
    for E in encoders:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    W = H if H else C
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += np.stack(T).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        W2, b2 = params[2], params[3]
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    with open(out_path, "wb") as f:
        f.write(out)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Tuning split: last 20%
    split_idx = int(n * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    # Fit encoders on training split
    encoders_train = fit_encoders(X_train, card)
    Z_train = apply_encoders(X_train, encoders_train)
    Z_val = apply_encoders(X_val, encoders_train)
    
    best_acc = -1.0
    best_H = None
    best_LR = None
    best_L2 = None
    best_seed = None
    
    # Hyperparameter search
    combo_idx = 0
    for H in H_CHOICES:
        for LR in LR_CHOICES:
            for L2 in L2_CHOICES:
                seed = BASE_SEED + combo_idx
                combo_idx += 1
                params, acc = train_model(Z_train, y_train, Z_val, y_val, H, LR, L2, MAX_EPOCHS_SEARCH, seed)
                if acc > best_acc:
                    best_acc = acc
                    best_H = H
                    best_LR = LR
                    best_L2 = L2
                    best_seed = seed
    print(f"Best tuning acc: {best_acc:.4f} with H={best_H}, LR={best_LR}, L2={best_L2}", file=sys.stderr)
    
    # Retrain on full data with best hyperparameters
    encoders_full = fit_encoders(X, card)
    Z_full = apply_encoders(X, encoders_full)
    epochs_full = min(MAX_EPOCHS_FULL, math.ceil(SAMPLES / n))
    final_params, _ = train_model(Z_full, y, None, None, best_H, best_LR, best_L2, epochs_full, best_seed)
    
    # Save weights
    save_weights(encoders_full, final_params, best_H, card["classes"], card["input"]["bytes"], sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

/* next record of a record file: 4-byte little-endian length, then the bytes. */
static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N =