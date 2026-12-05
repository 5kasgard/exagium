```hypothesis
Factorization Machine (label-fm) with low-rank embeddings captures pairwise feature interactions crucial for tabular data (e.g., education×occupation) while keeping inference cost O(d·k) with k=4–8. It should beat label-linear (0.8524) by modeling interactions without the overhead of a hidden layer. If dev accuracy ≤ label-linear or instructions/item ≥ label-mlp16 (2325), the family fails.
```

```python
"""Factorization Machine for tabular label tasks (label-fm).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x464D3131, d, k, C, reserved; float32 w0, w[d*256], v[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 256
MAX_EPOCHS = 50
PATIENCE = 5
LR_GRID = [0.1, 0.05, 0.02, 0.01]
L2_GRID = [1e-4, 1e-5]
K_GRID = [4, 8]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, d, k, C, lr, l2, max_epochs, batch, rng, verbose=False):
    n = X.shape[0]
    # parameters: w0, w[d*256], v[d*256*k]
    w0 = np.float32(0.0)
    w = np.zeros(d * 256, dtype=np.float32)
    v = rng.normal(0, 0.01, size=(d * 256, k)).astype(np.float32)
    # Adam moments
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_loss = float('inf')
    wait = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        epoch_loss = 0.0
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)
            # forward
            # linear part
            lin = w0 + np.sum(w[xb.reshape(-1)].reshape(bsz, d), axis=1)
            # interaction part
            v_sum = np.sum(v[xb.reshape(-1)].reshape(bsz, d, k), axis=1)  # (bsz, k)
            v_sq_sum = np.sum(v[xb.reshape(-1)].reshape(bsz, d, k) ** 2, axis=1)
            inter = 0.5 * np.sum(v_sum ** 2 - v_sq_sum, axis=1)
            score = lin + inter
            p = 1.0 / (1.0 + np.exp(-score))
            loss = -np.mean(yb * np.log(p + 1e-12) + (1 - yb) * np.log(1 - p + 1e-12))
            loss += 0.5 * l2 * (w0 * w0 + np.sum(w * w) + np.sum(v * v))
            epoch_loss += loss * bsz
            # gradients
            g = p - yb  # (bsz,)
            # w0
            gw0 = np.mean(g) + l2 * w0
            # w
            gw = np.zeros_like(w)
            np.add.at(gw, xb.reshape(-1), np.repeat(g, d))  # each example contributes g to its d features
            gw /= bsz
            gw += l2 * w
            # v
            gv = np.zeros_like(v)
            for f in range(k):
                v_sum_f = v_sum[:, f]  # (bsz,)
                for j in range(d):
                    idx_j = xb[:, j]  # (bsz,)
                    v_jf = v[idx_j, f]  # (bsz,)
                    grad_v_jf = g * (v_sum_f - v_jf)  # (bsz,)
                    np.add.at(gv[:, f], idx_j, grad_v_jf)
            gv /= bsz
            gv += l2 * v
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (gw0 * gw0)
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * (gw * gw)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * (gv * gv)
            m_v_hat = m_v / (1 - beta1 ** t)
            v_v_hat = v_v / (1 - beta2 ** t)
            v -= lr * m_v_hat / (np.sqrt(v_v_hat) + eps)
        epoch_loss /= n
        if verbose:
            print(f"epoch {epoch+1}: loss={epoch_loss:.6f}")
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return w0, w, v

def evaluate_fm(X, y, d, k, C, w0, w, v):
    n = X.shape[0]
    lin = w0 + np.sum(w[X.reshape(-1)].reshape(n, d), axis=1)
    v_sum = np.sum(v[X.reshape(-1)].reshape(n, d, k), axis=1)
    v_sq_sum = np.sum(v[X.reshape(-1)].reshape(n, d, k) ** 2, axis=1)
    inter = 0.5 * np.sum(v_sum ** 2 - v_sq_sum, axis=1)
    score = lin + inter
    pred = (score > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # validation split: last 20%
    val_size = n // 5
    X_train, y_train = X[:-val_size], y[:-val_size]
    X_val, y_val = X[-val_size:], y[-val_size:]

    best_acc = -1.0
    best_params = None
    best_model = None
    base_rng = np.random.default_rng(SEED)

    for k in K_GRID:
        for lr in LR_GRID:
            for l2 in L2_GRID:
                rng = np.random.default_rng(base_rng.integers(2**32))
                w0, w, v = train_fm(X_train, y_train, d, k, C, lr, l2, MAX_EPOCHS, BATCH, rng)
                acc = evaluate_fm(X_val, y_val, d, k, C, w0, w, v)
                print(f"k={k} lr={lr} l2={l2} val_acc={acc:.4f}")
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_model = (w0, w, v)

    print(f"Best: k={best_params[0]} lr={best_params[1]} l2={best_params[2]} acc={best_acc:.4f}")
    # Retrain on full data
    k, lr, l2 = best_params
    rng = np.random.default_rng(SEED)
    w0, w, v = train_fm(X, y, d, k, C, lr, l2, MAX_EPOCHS, BATCH, rng)

    # Write weights
    magic = 0x464D3131  # 'FM11'
    out = struct.pack("<IBBBB", magic, d, k, C, 0)  # d, k, C, reserved
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label-fm.
 * ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output: 1 byte class (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = *(uint32_t*)wb;
    if (magic != 0x464D3131) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = wb[4];
    int k = wb[5];
    int C = wb[6];
    // reserved = wb[7];
    if (d != 14 || C != 2 || k <= 0 || k > 32) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 8 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * k * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(wb + 8);
    float w0 = *p++;
    const float *w = p; p += d * 256;
    const float *v = p;  // d*256*k

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = w0;
        // linear part
        for (int j = 0; j < d; j++) {
            score += w[j * 256 + xi[j]];
        }
        // interaction part
        for (int f = 0; f < k; f++) {
            float sum_f = 0.0f, sq_sum_f = 0.0f;
            for (int j = 0; j < d; j++) {
                float v_jf = v[(j * 256 + xi[j]) * k + f];
                sum_f += v_jf;
                sq_sum_f += v_jf * v_jf;
            }
            score += 0.5f * (sum_f * sum_f - sq_sum_f);
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```