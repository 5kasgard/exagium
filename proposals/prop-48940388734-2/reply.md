```hypothesis
We propose a Factorization Machine family "label-fm". FMs model all pairwise feature interactions via low-rank latent vectors, which is crucial for tabular data where interactions (e.g., education × occupation) strongly predict income. The model adds only O(k·D) parameters over linear regression, keeping inference fast (O(k·d) per item). On Adult, we expect it to surpass label-linear (0.8524) and approach label-mlp16 (0.8591) with lower CPU cost than GBDT. If dev accuracy falls below 0.8524, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Encodes ordinal as z-scored, categorical as one-hot over training values (255=unseen).
Trains FM with binary cross-entropy, Adam, L2. Hyperparameters chosen on last 20% of train.in.
Exports per-byte lookup tables: magic 0x464D3100, d, k, C, bias, L[d][256], V[d][256][k] (float32 LE)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
K_CHOICES = [4, 8, 16]
LR_CHOICES = [1e-3, 3e-3]
L2_CHOICES = [1e-4, 1e-3]
BATCH = 64
MAX_EPOCHS = 100
SEED = 1
SAMPLES_PER_EPOCH = 600000  # same as label-linear

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encoders(X, types):
    """Return list of encoding matrices E_j (256 x dim_j) and total dim D."""
    encoders = []
    for j, t in enumerate(types):
        col = X[:, j]
        if t == "ordinal":
            v = col.astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256, dtype=np.float64) - mu) / sd)[:, None]  # (256,1)
        else:
            vals = np.unique(col)
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
        encoders.append(E.astype(np.float32))
    return encoders

def encode_batch(X, encoders):
    """X: (n, d) uint8 -> (n, D) float32 concatenated one-hot / scaled."""
    parts = [E[X[:, j]] for j, E in enumerate(encoders)]
    return np.concatenate(parts, axis=1)

def fm_forward(x, w, V, bias, k):
    """x: (n, D) float32. Returns logits (n,)."""
    linear = x @ w + bias
    XV = x @ V                     # (n, k)
    XV2 = (x * x) @ (V * V)        # (n, k)
    inter = 0.5 * np.sum(XV * XV - XV2, axis=1)
    return linear + inter

def fm_gradients(x, y, w, V, bias, k, l2):
    """Compute gradients for a batch. Returns (dw, dV, dbias)."""
    n = x.shape[0]
    logits = fm_forward(x, w, V, bias, k)
    probs = 1.0 / (1.0 + np.exp(-logits))
    diff = probs - y                # (n,)
    # bias gradient
    dbias = diff.sum()
    # linear gradient
    dw = x.T @ diff + l2 * w
    # interaction gradient
    XV = x @ V                      # (n, k)
    # dV = x^T @ (diff[:,None] * XV) - (x^2)^T @ (diff[:,None] * V)
    dV = x.T @ (diff[:, None] * XV) - (x * x).T @ (diff[:, None] * V)
    dV += l2 * V
    return dw, dV, dbias

def train_fm(X, y, encoders, k, lr, l2, epochs, batch, rng):
    """Train FM on full data, return w, V, bias."""
    D = X.shape[1]
    w = rng.normal(0, 0.01, D).astype(np.float32)
    V = rng.normal(0, 0.01, (D, k)).astype(np.float32)
    bias = np.float32(0.0)
    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_b, v_b = 0.0, 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    n = X.shape[0]
    steps_per_epoch = max(1, math.ceil(n / batch))
    total_steps = min(epochs * steps_per_epoch, math.ceil(SAMPLES_PER_EPOCH / batch))
    for _ in range(total_steps):
        idx = rng.permutation(n)[:batch]
        xb, yb = X[idx], y[idx]
        dw, dV, db = fm_gradients(xb, yb, w, V, bias, k, l2)
        t += 1
        # Adam update
        m_w = beta1 * m_w + (1 - beta1) * dw
        v_w = beta2 * v_w + (1 - beta2) * dw * dw
        w -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
        m_V = beta1 * m_V + (1 - beta1) * dV
        v_V = beta2 * v_V + (1 - beta2) * dV * dV
        V -= lr * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)
        m_b = beta1 * m_b + (1 - beta1) * db
        v_b = beta2 * v_b + (1 - beta2) * db * db
        bias -= lr * (m_b / (1 - beta1 ** t)) / (np.sqrt(v_b / (1 - beta2 ** t)) + eps)
    return w, V, bias

def evaluate(X, y, w, V, bias, k):
    logits = fm_forward(X, w, V, bias, k)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    # Build encoders from all training data (same as label-linear)
    encoders = build_encoders(X_raw, types)
    D = sum(E.shape[1] for E in encoders)

    # Encode full dataset
    X_enc = encode_batch(X_raw, encoders)

    # Split: last 20% for tuning (file order)
    n = X_enc.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X_enc[:split], X_enc[split:]
    y_tr, y_val = y[:split], y[split:]

    # Hyperparameter search on validation set
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                w, V, bias = train_fm(X_tr, y_tr, encoders, k, lr, l2, MAX_EPOCHS, BATCH, rng)
                acc = evaluate(X_val, y_val, w, V, bias, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2, w, V, bias)
    k, lr, l2, _, _, _ = best_params

    # Retrain on full data with best hyperparameters
    w, V, bias = train_fm(X_enc, y, encoders, k, lr, l2, MAX_EPOCHS, BATCH, rng)

    # Build per-byte lookup tables
    # L[j][v] = w_j^T * E_j[v]   (linear contribution)
    # Vtab[j][v][f] = V_j^T[f] * E_j[v]  (latent vector contribution)
    L_tabs = []
    V_tabs = []
    offset = 0
    for j, E in enumerate(encoders):
        dim = E.shape[1]
        w_j = w[offset:offset+dim]
        V_j = V[offset:offset+dim, :]   # (dim, k)
        L_j = E @ w_j                   # (256,)
        V_j_tab = E @ V_j               # (256, k)
        L_tabs.append(L_j.astype(np.float32))
        V_tabs.append(V_j_tab.astype(np.float32))
        offset += dim

    # Pack weights.bin
    # magic, d, k, C, bias, L[d*256], V[d*256*k]
    magic = 0x464D3100
    header = struct.pack("<4i", magic, d, k, C)
    bias_bytes = struct.pack("<f", bias)
    L_bytes = np.stack(L_tabs).astype("<f4").tobytes()
    V_bytes = np.stack(V_tabs).astype("<f4").tobytes()
    out = header + bias_bytes + L_bytes + V_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d from header). Output: one byte class (0/1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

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
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x464D3100) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d <= 0 || k <= 0 || C != 2) { fprintf(stderr, "bad header dims\n"); return 3; }
    // sizes: header 16 bytes, bias 4, L: d*256*4, V: d*256*k*4
    long expected = 16 + 4 + 4L * d * 256 * (1 + k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(wbuf + 16);
    const float *L = (const float *)(wbuf + 20);
    const float *V = L + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *accum = calloc(k, sizeof(float));
    float *sumsq = calloc(k, sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float logit = *bias;
        // reset accumulators
        for (int f = 0; f < k; f++) { accum[f] = 0.0f; sumsq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Lj = L + (long)j * 256;
            const float *Vj = V + (long)j * 256 * k;
            logit += Lj[v];
            for (int f = 0; f < k; f++) {
                float val = Vj[(long)v * k + f];
                accum[f] += val;
                sumsq[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) logit += 0.5f * (accum[f] * accum[f] - sumsq[f]);
        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    free(accum); free(sumsq);
    return 0;
}
```