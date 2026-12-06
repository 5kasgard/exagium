```hypothesis
Family: label-fm (Factorization Machine for tabular data).
Why: The Adult dataset has 14 fields with categorical and ordinal features. A degree-2 FM captures pairwise field interactions with low-rank embeddings (k=4), adding non-linearity beyond label-linear while keeping inference cheap (O(d²k) per item). It should beat linear (0.8524) and approach MLP (0.8591) at lower CPU cost.
Failure: If dev accuracy ≤ 0.8524 or instructions/item exceed label-linear by >2×, the model is not a good trade-off.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters chosen on the tuning split (last 20% of train.in)
K = 4            # embedding dimension
LR = 0.01        # Adam learning rate
L2 = 1e-4        # L2 regularization
BATCH = 256      # minibatch size
EPOCHS = 20      # full-data epochs after tuning
SEED = 1         # deterministic seed

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, linear_w, emb, bias):
    """X: (n, d) uint8; returns logits (n, C)"""
    n, d = X.shape
    C = linear_w.shape[2]
    logits = np.zeros((n, C), dtype=np.float32)
    # linear term
    for c in range(C):
        for f in range(d):
            logits[:, c] += linear_w[f, X[:, f], c]
    # pairwise interactions per class
    for c in range(C):
        for i in range(d):
            vi = emb[c, i, X[:, i], :]  # (n, k)
            for j in range(i + 1, d):
                vj = emb[c, j, X[:, j], :]
                logits[:, c] += np.sum(vi * vj, axis=1)
    logits += bias
    return logits

def train_fm(X, y, linear_w, emb, bias, rng):
    n, d = X.shape
    C = linear_w.shape[2]
    k = emb.shape[3]
    # Adam state
    m_lin = np.zeros_like(linear_w); v_lin = np.zeros_like(linear_w)
    m_emb = np.zeros_like(emb); v_emb = np.zeros_like(emb)
    m_bias = np.zeros_like(bias); v_bias = np.zeros_like(bias)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    steps_per_epoch = math.ceil(n / BATCH)
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]; yb = y[idx]
            t += 1
            # forward
            logits = fm_forward(xb, linear_w, emb, bias)
            probs = sigmoid(logits)
            # gradient of binary cross-entropy w.r.t logits (for class 1 only, but we have two logits)
            # We treat it as two-class with softmax: grad = probs - onehot
            onehot = np.zeros_like(probs)
            onehot[np.arange(len(yb)), yb] = 1.0
            grad_logits = (probs - onehot).astype(np.float32) / len(yb)
            # gradients
            grad_lin = np.zeros_like(linear_w)
            grad_emb = np.zeros_like(emb)
            grad_bias = grad_logits.sum(axis=0)
            for c in range(C):
                g = grad_logits[:, c]  # (batch,)
                # linear
                for f in range(d):
                    np.add.at(grad_lin[f, :, c], xb[:, f], g)
                # embeddings
                for i in range(d):
                    vi = emb[c, i, xb[:, i], :]  # (batch, k)
                    for j in range(i + 1, d):
                        vj = emb[c, j, xb[:, j], :]
                        # d(vi·vj)/dvi = vj
                        np.add.at(grad_emb[c, i, xb[:, i], :], np.arange(len(yb))[:, None], g[:, None] * vj)
                        np.add.at(grad_emb[c, j, xb[:, j], :], np.arange(len(yb))[:, None], g[:, None] * vi)
            # L2
            grad_lin += L2 * linear_w
            grad_emb += L2 * emb
            # Adam update
            for param, grad, m, v in [
                (linear_w, grad_lin, m_lin, v_lin),
                (emb, grad_emb, m_emb, v_emb),
                (bias, grad_bias, m_bias, v_bias)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # --- tuning on last 20% ---
    n = X.shape[0]
    val_size = int(0.2 * n)
    train_size = n - val_size
    X_tr, X_val = X[:train_size], X[train_size:]
    y_tr, y_val = y[:train_size], y[train_size:]

    best_acc = -1.0
    best_cfg = None
    for k in (4, 8):
        for lr in (0.01, 0.005):
            for l2 in (1e-4, 1e-5):
                # init
                linear_w = np.zeros((d, 256, C), dtype=np.float32)
                emb = rng.normal(0, 0.01, (C, d, 256, k)).astype(np.float32)
                bias = np.zeros(C, dtype=np.float32)
                # train on train split
                global K, LR, L2, EPOCHS
                K, LR, L2, EPOCHS = k, lr, l2, 10
                train_fm(X_tr, y_tr, linear_w, emb, bias, rng)
                # evaluate
                logits = fm_forward(X_val, linear_w, emb, bias)
                pred = logits.argmax(axis=1)
                acc = (pred == y_val).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (k, lr, l2, linear_w.copy(), emb.copy(), bias.copy())
    print(f"Tuning best: k={best_cfg[0]}, lr={best_cfg[1]}, l2={best_cfg[2]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # --- retrain on full data with best config ---
    k, lr, l2, linear_w, emb, bias = best_cfg
    K, LR, L2, EPOCHS = k, lr, l2, 20
    train_fm(X, y, linear_w, emb, bias, rng)

    # --- write weights ---
    # format: magic, d, k, C, linear_w[d*256*C], emb[C*d*256*k], bias[C]
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, k, C)
    out += linear_w.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k <= 0 || k > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * C
        + 4L * C * d * 256 * k
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *linear_w = p; p += (long)d * 256 * C;
    const float *emb = p; p += (long)C * d * 256 * k;
    const float *bias = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = bias[c];

        // linear term
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < d; f++) {
                logits[c] += linear_w[((long)f * 256 + xi[f]) * C + c];
            }
        }

        // pairwise interactions
        for (int c = 0; c < C; c++) {
            for (int f1 = 0; f1 < d; f1++) {
                const float *v1 = emb + ((long)c * d * 256 + (long)f1 * 256 + xi[f1]) * k;
                for (int f2 = f1 + 1; f2 < d; f2++) {
                    const float *v2 = emb + ((long)c * d * 256 + (long)f2 * 256 + xi[f2]) * k;
                    float dot = 0.0f;
                    for (int kk = 0; kk < k; kk++) dot += v1[kk] * v2[kk];
                    logits[c] += dot;
                }
            }
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```