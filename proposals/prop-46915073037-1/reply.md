```hypothesis
We propose label-hashngram: a linear model over hashed n-gram features (lengths 1–4) trained with Adam. The 16‑byte context yields up to 58 n‑grams; hashing them into a fixed table (e.g., 2¹⁸ slots) gives a sparse binary feature vector. A multinomial logistic regression on these features captures local character statistics with strong generalization, bridging the gap between per‑position one‑hot (label‑linear) and classical n‑gram smoothing (label‑kn). It should reach ~0.50 dev accuracy at a fraction of label‑gbdt’s CPU cost. If dev accuracy stays below 0.45, hash collisions or insufficient capacity are the likely culprits.
```

```python
"""label-hashngram: linear model over hashed n-gram features (lengths 1..max_n).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x484E474C, int32 hash_size, max_n, C; float32 W[hash_size][C], float32 bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train)
GRID = [
    {"hash_size": 131072, "max_n": 3, "lr": 0.01, "l2": 1e-4, "epochs": 8},
    {"hash_size": 131072, "max_n": 4, "lr": 0.01, "l2": 1e-4, "epochs": 8},
    {"hash_size": 262144, "max_n": 3, "lr": 0.003, "l2": 1e-4, "epochs": 10},
    {"hash_size": 262144, "max_n": 4, "lr": 0.003, "l2": 1e-4, "epochs": 10},
]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS_FULL = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fnv1a_32(buf):
    h = 0x811c9dc5
    for b in buf:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def get_feature_indices(context, max_n, hash_size):
    """Return sorted unique hashed indices for all n-grams (1..max_n) in context."""
    idxs = []
    L = len(context)
    for n in range(1, max_n + 1):
        for start in range(L - n + 1):
            h = fnv1a_32(context[start:start + n])
            idxs.append(h % hash_size)
    # deduplicate
    if not idxs:
        return []
    idxs.sort()
    uniq = [idxs[0]]
    for v in idxs[1:]:
        if v != uniq[-1]:
            uniq.append(v)
    return uniq


def train_model(X, y, hash_size, max_n, C, lr, l2, batch_size, epochs, rng):
    n = X.shape[0]
    # Initialize weights
    W = rng.uniform(-0.01, 0.01, (hash_size, C)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(bias), np.zeros_like(bias)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            batch_x = X[idx]
            batch_y = y[idx]
            bsz = len(idx)
            # Accumulate gradients
            grad_W = np.zeros_like(W)
            grad_b = np.zeros_like(bias)
            for i in range(bsz):
                feats = get_feature_indices(batch_x[i], max_n, hash_size)
                if not feats:
                    logits = bias
                else:
                    logits = bias + W[feats].sum(axis=0)
                # Softmax
                logits -= logits.max()
                exp_logits = np.exp(logits, dtype=np.float32)
                probs = exp_logits / exp_logits.sum()
                # Gradient
                probs[batch_y[i]] -= 1.0
                grad = probs / bsz
                grad_b += grad
                if feats:
                    grad_W[feats] += grad
            # L2
            grad_W += l2 * W
            # Adam update
            t += 1
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * (grad_W * grad_W)
            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * (grad_b * grad_b)
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
            bias -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
    return W, bias


def evaluate(X, y, W, bias, hash_size, max_n, C):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        feats = get_feature_indices(X[i], max_n, hash_size)
        if feats:
            logits = bias + W[feats].sum(axis=0)
        else:
            logits = bias
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    rng_base = np.random.default_rng(SEED)
    best_acc = -1.0
    best_cfg = None
    best_W = None
    best_bias = None

    for cfg in GRID:
        rng = np.random.default_rng(SEED + hash(tuple(cfg.items())))
        W, bias = train_model(train_X, train_y, cfg["hash_size"], cfg["max_n"], C,
                              cfg["lr"], cfg["l2"], BATCH, cfg["epochs"], rng)
        acc = evaluate(tune_X, tune_y, W, bias, cfg["hash_size"], cfg["max_n"], C)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_W, best_bias = W.copy(), bias.copy()

    # Retrain on full data with best config
    rng_full = np.random.default_rng(SEED + 12345)
    W_full, bias_full = train_model(X, y, best_cfg["hash_size"], best_cfg["max_n"], C,
                                    best_cfg["lr"], best_cfg["l2"], BATCH, MAX_EPOCHS_FULL, rng_full)

    # Write weights
    magic = 0x484E474C  # 'HNGL'
    hash_size = best_cfg["hash_size"]
    max_n = best_cfg["max_n"]
    header = struct.pack("<4i", magic, hash_size, max_n, C)
    out = header + W_full.astype("<f4").tobytes() + bias_full.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-hashngram infer: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x484E474C, int32 hash_size, max_n, C; float32 W[hash_size][C], float32 bias[C]. */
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

static uint32_t fnv1a_32(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5u;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484E474C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int hash_size = hd[1], max_n = hd[2], C = hd[3];
    if (C < 1 || C > 256 || hash_size <= 0 || max_n < 1 || max_n > 16) {
        fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16L + 4L * hash_size * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *bias = W + (long)hash_size * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    unsigned int *feat_idx = malloc(sizeof(unsigned int) * 136); /* max 16*17/2 = 136 n-grams */

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        int nfeat = 0;
        for (int n = 1; n <= max_n; n++) {
            for (int start = 0; start <= 16 - n; start++) {
                uint32_t h = fnv1a_32(xi + start, n);
                feat_idx[nfeat++] = h % (uint32_t)hash_size;
            }
        }
        /* deduplicate */
        if (nfeat > 1) {
            for (int a = 0; a < nfeat; a++) {
                for (int b = a + 1; b < nfeat; ) {
                    if (feat_idx[b] == feat_idx[a]) {
                        feat_idx[b] = feat_idx[--nfeat];
                    } else b++;
                }
            }
        }

        memcpy(scores, bias, sizeof(float) * C);
        for (int f = 0; f < nfeat; f++) {
            const float *wrow = W + (long)feat_idx[f] * C;
            for (int c = 0; c < C; c++) scores[c] += wrow[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```