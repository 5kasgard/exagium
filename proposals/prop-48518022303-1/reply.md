```hypothesis
Family: label-ngram-hash (hashed n-gram features + multinomial logistic regression).
Why: tinyshakespeare has strong local character statistics; n-grams up to length 4 capture
     the bulk of predictive power (like Kneser-Ney) but a learned linear model on hashed
     features avoids explicit count tables, scales to longer contexts, and lets Adam
     optimize the interpolation weights discriminatively. Hash collisions act as regularization.
Failure sign: dev accuracy ≤ 0.5157 (label-kn) or >2× label-linear's CPU cost.
```
```python
"""label-ngram-hash: multinomial logistic regression on hashed n-gram features (n=1..4).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in, then retrained on all train.
Exported weights: magic 0x4E47484C, feature_size, max_order, num_hashes, C;
float32 bases[4]; float32 W[feature_size][C]; float32 b[C]."""
import json, math, struct, sys
import numpy as np

SEED = 1
PRIME = 4294967291  # 2^32 - 5
BASES = [257, 263, 269, 271]  # for up to 4 hash functions
TUNE_FRAC = 0.2
SAMPLES = 600000
BATCH = 64
LR = 3e-3
L2 = 1e-4
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(contexts, feature_size, max_order, num_hashes):
    n = contexts.shape[0]
    feats = np.zeros((n, feature_size), dtype=np.float32)
    for i in range(n):
        ctx = contexts[i]
        for order in range(1, max_order + 1):
            for start in range(0, 17 - order):
                ng = ctx[start:start + order]
                for h in range(num_hashes):
                    hv = 0
                    for b in ng:
                        hv = (hv * BASES[h] + (b + 1)) % PRIME
                    idx = hv % feature_size
                    feats[i, idx] += 1.0
    return feats

def softmax_grad(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def train_on_split(X, y, feature_size, max_order, num_hashes, C, rng):
    Z = compute_features(X, feature_size, max_order, num_hashes)
    n, d = Z.shape
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            beta1, beta2 = 0.9, 0.999
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * grad_W * grad_W
            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * grad_b * grad_b
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b

def evaluate(W, b, X, y, feature_size, max_order, num_hashes):
    Z = compute_features(X, feature_size, max_order, num_hashes)
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    split = int(n * (1 - TUNE_FRAC))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    # hyperparameter grid
    best_acc, best_cfg = -1, None
    for feature_size in (1024, 2048, 4096):
        for max_order in (3, 4):
            for num_hashes in (2, 4):
                rng = np.random.default_rng(SEED)
                W, b = train_on_split(X_tr, y_tr, feature_size, max_order, num_hashes, C, rng)
                acc = evaluate(W, b, X_te, y_te, feature_size, max_order, num_hashes)
                if acc > best_acc:
                    best_acc, best_cfg = acc, (feature_size, max_order, num_hashes, W, b)
    print(f"tune acc {best_acc:.4f} cfg {best_cfg[:3]}", file=sys.stderr)

    # retrain on all data with best config
    feature_size, max_order, num_hashes, _, _ = best_cfg
    rng = np.random.default_rng(SEED)
    W, b = train_on_split(X, y, feature_size, max_order, num_hashes, C, rng)

    # write weights
    magic = 0x4E47484C  # "NGHL"
    out = struct.pack("<5i", magic, feature_size, max_order, num_hashes, C)
    out += np.array(BASES, dtype=np.int32).tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-ngram-hash inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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

static uint32_t hash_ngram(const unsigned char *ng, int len, uint32_t base) {
    const uint32_t PRIME = 4294967291u;
    uint32_t hv = 0;
    for (int i = 0; i < len; i++) hv = (hv * base + (ng[i] + 1)) % PRIME;
    return hv;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x4E47484C) { fprintf(stderr, "bad weights\n"); return 3; }
    int feature_size = hd[1], max_order = hd[2], num_hashes = hd[3], C = hd[4];
    if (feature_size <= 0 || max_order < 1 || max_order > 4 || num_hashes < 1 || num_hashes > 4 || C < 1 || C > 256) {
        fprintf(stderr, "bad header\n"); return 3;
    }
    const uint32_t *bases = hd + 5;
    const float *W = (const float *)(bases + 4);
    const float *b = W + (long)feature_size * C;
    long expected = 24 + 4L * feature_size * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = calloc(feature_size, sizeof(float));
    float *scores = malloc(C * sizeof(float));
    unsigned char ctx[16];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memcpy(ctx, xi, 16);
        memset(feat, 0, feature_size * sizeof(float));
        for (int order = 1; order <= max_order; order++) {
            for (int start = 0; start <= 16 - order; start++) {
                for (int h = 0; h < num_hashes; h++) {
                    uint32_t hv = hash_ngram(ctx + start, order, bases[h]);
                    feat[hv % feature_size] += 1.0f;
                }
            }
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < feature_size; f++) {
            if (feat[f] == 0.0f) continue;
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += feat[f] * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```