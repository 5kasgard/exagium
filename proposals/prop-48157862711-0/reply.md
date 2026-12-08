```hypothesis
Family: label-linear-local (linear model with 2x2 interaction features).
Why: Optdigits 8x8 pixels have local structure; adding 49 2x2 products captures simple shape interactions.
A linear model on 113 features (64 pixels + 49 products) stays fast (≈1k multiply-adds) but should exceed label-linear's 0.9613.
Failure: If dev accuracy ≤0.9613 or inference cost >2× label-linear, the idea does not work.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"lr": 3e-3, "l2": 1e-4, "epochs": 100, "batch": 64},
    {"lr": 1e-3, "l2": 1e-4, "epochs": 100, "batch": 64},
    {"lr": 3e-3, "l2": 1e-3, "epochs": 100, "batch": 64},
    {"lr": 1e-3, "l2": 1e-3, "epochs": 100, "batch": 64},
]
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8. Returns (n, 113) float64: 64 pixels + 49 2x2 products."""
    n = X_bytes.shape[0]
    feats = np.zeros((n, 113), dtype=np.float64)
    feats[:, :64] = X_bytes
    # 2x2 products, row-major over 7x7 grid
    idx = 64
    for r in range(7):
        for c in range(7):
            p = X_bytes[:, r*8 + c].astype(np.float64)
            p *= X_bytes[:, r*8 + c + 1]
            p *= X_bytes[:, (r+1)*8 + c]
            p *= X_bytes[:, (r+1)*8 + c + 1]
            feats[:, idx] = p
            idx += 1
    return feats

def zscore_fit(feats):
    mu = feats.mean(axis=0)
    sd = feats.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd

def zscore_apply(feats, mu, sd):
    return (feats - mu) / sd

def softmax_grad(logits, y):
    # logits: (n, C), y: (n,)
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n  # gradient w.r.t. logits

def train_one(X, y, C, hp, rng):
    n, d = X.shape
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(hp["epochs"]):
        order = rng.permutation(n)
        for s in range(0, n, hp["batch"]):
            idx = order[s:s + hp["batch"]]
            xb, yb = X[idx], y[idx]
            logits = xb @ W + b
            g = softmax_grad(logits, yb).astype(np.float32)
            gradW = xb.T @ g + hp["l2"] * W
            gradb = g.sum(axis=0)
            t += 1
            # Adam
            for param, grad, m, v in [(W, gradW, mW, vW), (b, gradb, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= hp["lr"] * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def accuracy(X, y, W, b):
    logits = X @ W + b
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # Split: last 20% for tuning
    split = int(n * 0.8)
    X_tr, X_tune = X_bytes[:split], X_bytes[split:]
    y_tr, y_tune = y[:split], y[split:]

    # Feature extraction
    feats_tr = extract_features(X_tr)
    feats_tune = extract_features(X_tune)
    mu, sd = zscore_fit(feats_tr)
    Z_tr = zscore_apply(feats_tr, mu, sd).astype(np.float32)
    Z_tune = zscore_apply(feats_tune, mu, sd).astype(np.float32)

    # Grid search
    best_acc, best_hp, best_W, best_b = -1, None, None, None
    for i, hp in enumerate(GRID):
        rng = np.random.default_rng(SEED + i)
        W, b = train_one(Z_tr, y_tr, C, hp, rng)
        acc = accuracy(Z_tune, y_tune, W, b)
        if acc > best_acc:
            best_acc, best_hp, best_W, best_b = acc, hp, W, b

    # Retrain on full data with best hyperparameters
    feats_all = extract_features(X_bytes)
    mu_all, sd_all = zscore_fit(feats_all)
    Z_all = zscore_apply(feats_all, mu_all, sd_all).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W_final, b_final = train_one(Z_all, y, C, best_hp, rng)

    # Save weights: magic, n_features, n_classes, mu[113], sd[113], W[113,10], b[10]
    magic = 0x4C4C4F43  # "LLOC"
    n_features = 113
    out = struct.pack("<4i", magic, n_features, C, 0)  # last int unused
    out += mu_all.astype("<f4").tobytes()
    out += sd_all.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x4C4C4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_features = hd[1], C = hd[2];
    if (n_features != 113 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (n_features * 2 + (long)n_features * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + n_features;
    const float *W = sd + n_features;
    const float *b = W + (long)n_features * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_features);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // 64 pixels
        for (int j = 0; j < 64; j++) feat[j] = xi[j];
        // 49 2x2 products
        int idx = 64;
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 7; c++) {
                float p = xi[r*8 + c];
                p *= xi[r*8 + c + 1];
                p *= xi[(r+1)*8 + c];
                p *= xi[(r+1)*8 + c + 1];
                feat[idx++] = p;
            }
        }
        // z-score and compute scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < n_features; j++) {
            float z = (feat[j] - mu[j]) / sd[j];
            const float *w = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += z * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```