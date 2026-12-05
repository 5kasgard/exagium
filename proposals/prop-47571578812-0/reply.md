```hypothesis
Family: label-poly2. Logistic regression on degree-2 polynomial features (bias, linear, all pairwise products) of the 64 pixels.
Why: Pixel interactions capture stroke patterns; polynomial kernel is known to work well on optdigits. 2145 features keep inference fast (O(200k FLOPs)).
Failure: If dev accuracy <= 0.9613 (label-linear) or inference cost > 2x label-linear.
```

```python
import json, math, struct, sys
import numpy as np

L2_GRID = [1e-3, 1e-2, 1e-1]
LR_GRID = [1e-3, 3e-3]
BATCH = 64
EPOCHS_GRID = 30
EPOCHS_FULL = 50
SEED = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def poly_features(X):
    n = X.shape[0]
    phi = np.empty((n, 2145), dtype=np.float32)
    phi[:, 0] = 1.0
    phi[:, 1:65] = X
    idx = 65
    for i in range(64):
        for j in range(i, 64):
            phi[:, idx] = X[:, i] * X[:, j]
            idx += 1
    return phi

def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)

def accuracy(probs, y):
    return (probs.argmax(axis=1) == y).mean()

def train_logreg(phi, y, C, lr, l2, epochs, batch_size, rng):
    n, d = phi.shape
    W = rng.normal(0, np.sqrt(2.0/d), (d, C)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s+batch_size]
            xb = phi[idx]
            yb = y[idx]
            logits = xb @ W
            probs = softmax(logits)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad = (xb.T @ probs) / len(yb) + l2 * W
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9**t)
            v_hat = v / (1 - 0.999**t)
            W -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32) / 16.0
    n_train = int(0.8 * n)
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]
    phi_train = poly_features(X_train)
    phi_val = poly_features(X_val)
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_W = None
    best_lr = None
    best_l2 = None
    for lr in LR_GRID:
        for l2 in L2_GRID:
            W = train_logreg(phi_train, y_train, C, lr, l2, EPOCHS_GRID, BATCH, rng)
            probs_val = softmax(phi_val @ W)
            acc = accuracy(probs_val, y_val)
            if acc > best_acc:
                best_acc = acc
                best_W = W.copy()
                best_lr = lr
                best_l2 = l2
    phi_full = poly_features(X)
    rng_full = np.random.default_rng(SEED)
    W_final = train_logreg(phi_full, y, C, best_lr, best_l2, EPOCHS_FULL, BATCH, rng_full)
    magic = 0x504F4C32
    num_features = 2145
    num_classes = C
    out = struct.pack("<3i", magic, num_features, num_classes)
    out += W_final.astype("<f4").tobytes()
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
    if (nw < 12 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_features = hd[1];
    int num_classes = hd[2];
    if (num_features != 2145 || num_classes != 10) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 12 + 4L * num_features * num_classes;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float features[2145];
    float scores[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = xi[j] / 16.0f;
        features[0] = 1.0f;
        for (int j = 0; j < 64; j++) features[1 + j] = xf[j];
        int idx = 65;
        for (int i1 = 0; i1 < 64; i1++) {
            for (int i2 = i1; i2 < 64; i2++) {
                features[idx++] = xf[i1] * xf[i2];
            }
        }
        for (int c = 0; c < 10; c++) scores[c] = 0.0f;
        for (int f = 0; f < 2145; f++) {
            float wf = features[f];
            if (wf == 0.0f) continue;
            const float *wcol = W + f * 10;
            for (int c = 0; c < 10; c++) scores[c] += wf * wcol[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < 10; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```