```hypothesis
We propose a Factorization Machine (FM) family, "label-fm", which models pairwise feature interactions via low-rank latent vectors. On tabular data with mixed ordinal/categorical features binned to 256 values, FMs capture non-linear interactions while remaining extremely fast at inference (O(d·k) with k=8). The Adult dataset is known to benefit from feature crosses. We expect dev accuracy >0.855 (beating label-linear) with inference cost ~1000 Ir/item. If accuracy ≤0.852 or cost >2000 Ir/item, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Trains an FM with bias, linear weights, and latent vectors (k=8 chosen on tuning split).
Exported as: magic(0x464D3132), d, k, C; float32 bias, w[d][256], V[d][256][k]."""
import json, math, struct, sys
import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = {
    'k': [4, 8, 16],
    'lr': [0.01, 0.005, 0.001],
    'l2': [1e-3, 1e-4],
}
BATCH = 256
EPOCHS_TUNE = 5
EPOCHS_FULL = 20
SAMPLES_PER_EPOCH = 600000  # same as label-linear baseline


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, bias, w, V):
    """X: (n, d) uint8. Returns scores (n,)."""
    n, d = X.shape
    k = V.shape[2]
    # linear part
    scores = np.full(n, bias, dtype=np.float32)
    for i in range(d):
        scores += w[i, X[:, i]]
    # pairwise part via (sum V)^2 - sum V^2
    sumV = np.zeros((n, k), dtype=np.float32)
    sumV_sq = np.zeros((n, k), dtype=np.float32)
    for i in range(d):
        Vi = V[i, X[:, i]]          # (n, k)
        sumV += Vi
        sumV_sq += Vi * Vi
    pairwise = 0.5 * np.sum(sumV * sumV - sumV_sq, axis=1)
    scores += pairwise
    return scores


def fm_backward(X, y, scores, bias, w, V, l2):
    """Compute gradients for a batch. Returns (gbias, gw, gV)."""
    n, d = X.shape
    k = V.shape[2]
    # derivative of binary cross-entropy: sigmoid(scores) - y
    p = 1.0 / (1.0 + np.exp(-scores))
    dL = (p - y).astype(np.float32)   # (n,)
    # bias gradient
    gbias = float(np.sum(dL))
    # linear gradients
    gw = np.zeros_like(w)
    for i in range(d):
        np.add.at(gw[i], X[:, i], dL)
    # latent vector gradients
    gV = np.zeros_like(V)
    # precompute sumV per sample
    sumV = np.zeros((n, k), dtype=np.float32)
    for i in range(d):
        sumV += V[i, X[:, i]]
    for i in range(d):
        Vi = V[i, X[:, i]]            # (n, k)
        # grad for V_i: (sumV - Vi) * dL[:, None]
        grad_Vi = (sumV - Vi) * dL[:, np.newaxis]
        np.add.at(gV[i], X[:, i], grad_Vi)
    # L2 regularization
    gw += l2 * w
    gV += l2 * V
    return gbias, gw, gV


def train_fm(X, y, k, lr, l2, epochs, batch_size, rng):
    n, d = X.shape
    # initialize parameters
    bias = 0.0
    w = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    max_epochs = min(epochs, math.ceil(SAMPLES_PER_EPOCH / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            Xb, yb = X[idx], y[idx]
            scores = fm_forward(Xb, bias, w, V)
            gbias, gw, gV = fm_backward(Xb, yb, scores, bias, w, V, l2)
            t += 1
            # Adam updates
            m_bias = beta1 * m_bias + (1 - beta1) * gbias
            v_bias = beta2 * v_bias + (1 - beta2) * (gbias * gbias)
            bias -= lr * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * (gw * gw)
            w -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * (gV * gV)
            V -= lr * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)
    return bias, w, V


def evaluate(X, y, bias, w, V):
    scores = fm_forward(X, bias, w, V)
    pred = (scores > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_acc = -1
    best_params = None
    best_state = None
    # grid search
    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                bias, w, V = train_fm(X_train, y_train, k, lr, l2, EPOCHS_TUNE, BATCH, RNG)
                acc = evaluate(X_val, y_val, bias, w, V)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_state = (bias, w, V)
    print(f"Tuning best: k={best_params[0]}, lr={best_params[1]}, l2={best_params[2]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # retrain on full data with best hyperparameters
    k, lr, l2 = best_params
    bias, w, V = train_fm(X, y, k, lr, l2, EPOCHS_FULL, BATCH, RNG)
    # final evaluation on full train (just for logging)
    acc = evaluate(X, y, bias, w, V)
    print(f"Train accuracy: {acc:.4f}", file=sys.stderr)

    # save weights
    d = X.shape[1]
    C = card["classes"]
    magic = 0x464D3132  # "FM12" in little-endian
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", bias)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label-fm family.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3132) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k <= 0 || k > 32) { fprintf(stderr, "bad dimensions\n"); return 3; }
    // expected size: 16 (header) + 4 (bias) + d*256*4 (w) + d*256*k*4 (V)
    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * k * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float bias = *ptr++;
    float *w = ptr; ptr += d * 256;
    float *V = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = (float *)malloc(k * sizeof(float));
    if (!sumV) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = bias;
        // zero sumV
        for (int u = 0; u < k; u++) sumV[u] = 0.0f;

        // linear part and accumulate sumV
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            score += w[j * 256 + v];
            float *Vj = V + (j * 256 + v) * k;
            for (int u = 0; u < k; u++) sumV[u] += Vj[u];
        }

        // pairwise part: 0.5 * (sumV^2 - sum V^2)
        float sumV_sq = 0.0f, sum_sq_V = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            float *Vj = V + (j * 256 + v) * k;
            for (int u = 0; u < k; u++) {
                float val = Vj[u];
                sum_sq_V += val * val;
            }
        }
        for (int u = 0; u < k; u++) sumV_sq += sumV[u] * sumV[u];
        score += 0.5f * (sumV_sq - sum_sq_V);

        // sigmoid and predict
        float p = 1.0f / (1.0f + expf(-score));
        unsigned char pred = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(sumV);
    free(wb);
    if (x) free(x);
    return 0;
}
```