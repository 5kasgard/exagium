```hypothesis
Family: label-hashngram – a linear model over hashed n-gram features (orders 1–16) and position-specific unigrams, trained with sparse Adam.  
Why it should beat label-kn (0.5157): Kneser-Ney uses fixed discounting and backoff; this model learns optimal interpolation weights for every n-gram via gradient descent, while hashing allows millions of n-grams to fit in a fixed-size weight matrix. The 16-byte context is short enough that all n-grams up to length 16 are feasible, and the learned weights can capture non-linear interactions (e.g., "the " vs " a ") that fixed smoothing cannot.  
Failure signal: dev accuracy ≤ 0.5157 (does not surpass the Kneser-Ney baseline).
```

```python
"""label-hashngram: linear model over hashed n-grams (orders 1..16) + position unigrams, sparse Adam.
train.py card.json train.in train.key weights.bin  (deterministic, seed=1, single thread)"""
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyper-parameter grid searched on the tuning split (last 20% of train.in in file order)
GRID = {
    "num_buckets": [2**16, 2**17, 2**18],   # 65k, 131k, 262k
    "lr": [0.1, 0.05, 0.01],
    "l2": [1e-4, 1e-5],
    "epochs": [5, 10, 15],
}
BATCH = 256
MAGIC = 0x484E474C  # "LGNH" little-endian


def fnv1a_32(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_buckets(ctx: bytes, num_buckets: int):
    """Return sorted unique bucket indices for a 16-byte context."""
    buckets = {0}  # bucket 0 = bias
    # n-grams of order 1..16 ending at the last byte
    for order in range(1, 17):
        ngram = ctx[-order:]
        h = fnv1a_32(ngram)
        buckets.add(h % num_buckets)
    # position-specific unigrams
    for pos, b in enumerate(ctx):
        h = fnv1a_32(bytes([pos, b]))
        buckets.add(h % num_buckets)
    return sorted(buckets)


def softmax(logits):
    logits = logits - logits.max()
    exp = np.exp(logits, dtype=np.float32)
    return exp / exp.sum()


def predict_batch(buckets_list, W, C):
    """buckets_list: list of 1-D arrays of bucket indices. Returns predictions (n,)"""
    n = len(buckets_list)
    preds = np.empty(n, dtype=np.int64)
    for i, b in enumerate(buckets_list):
        scores = W[b].sum(axis=0)          # (C,)
        preds[i] = scores.argmax()
    return preds


def train_eval(config, X_tr, y_tr, X_val, y_val, C):
    num_buckets = config["num_buckets"]
    lr = config["lr"]
    l2 = config["l2"]
    epochs = config["epochs"]

    # Precompute buckets
    print("  precomputing buckets...", file=sys.stderr)
    buckets_tr = [np.array(extract_buckets(x.tobytes(), num_buckets), dtype=np.int32) for x in X_tr]
    buckets_val = [np.array(extract_buckets(x.tobytes(), num_buckets), dtype=np.int32) for x in X_val]

    # Parameters
    W = np.random.default_rng(SEED).normal(0, 0.01, (num_buckets, C)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    n_tr = len(X_tr)
    idx = np.arange(n_tr)
    rng = np.random.default_rng(SEED)

    for ep in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n_tr, BATCH):
            batch_idx = idx[s:s+BATCH]
            t += 1
            # accumulate gradients per bucket (sparse)
            grad_acc = {}
            for i in batch_idx:
                b = buckets_tr[i]
                scores = W[b].sum(axis=0)               # (C,)
                probs = softmax(scores)
                probs[y_tr[i]] -= 1.0                    # gradient of cross-entropy
                for bucket in b:
                    if bucket not in grad_acc:
                        grad_acc[bucket] = probs.copy()
                    else:
                        grad_acc[bucket] += probs
            # Adam update for buckets that received gradients
            for bucket, g in grad_acc.items():
                g = g.astype(np.float32) / len(batch_idx) + l2 * W[bucket]
                m[bucket] = beta1 * m[bucket] + (1 - beta1) * g
                v[bucket] = beta2 * v[bucket] + (1 - beta2) * (g * g)
                m_hat = m[bucket] / (1 - beta1 ** t)
                v_hat = v[bucket] / (1 - beta2 ** t)
                W[bucket] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # Validation accuracy
    preds = predict_batch(buckets_val, W, C)
    acc = (preds == y_val).mean()
    return acc, W


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65

    X_raw = records(sys.argv[2])
    y_raw = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_raw), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_raw], dtype=np.int64)

    # Split: last 20% in file order for tuning
    n = len(X)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    print(f"Train {len(X_tr)}, Val {len(X_val)}", file=sys.stderr)

    best_acc = -1.0
    best_config = None
    best_W = None

    for num_buckets in GRID["num_buckets"]:
        for lr in GRID["lr"]:
            for l2 in GRID["l2"]:
                for epochs in GRID["epochs"]:
                    config = {"num_buckets": num_buckets, "lr": lr, "l2": l2, "epochs": epochs}
                    print(f"Trying {config}...", file=sys.stderr)
                    acc, W = train_eval(config, X_tr, y_tr, X_val, y_val, C)
                    print(f"  val acc = {acc:.4f}", file=sys.stderr)
                    if acc > best_acc:
                        best_acc = acc
                        best_config = config
                        best_W = W.copy()

    print(f"Best config: {best_config}, acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    print("Retraining on full data...", file=sys.stderr)
    buckets_all = [np.array(extract_buckets(x.tobytes(), best_config["num_buckets"]), dtype=np.int32) for x in X]

    W = np.random.default_rng(SEED).normal(0, 0.01, (best_config["num_buckets"], C)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    n_all = len(X)
    idx = np.arange(n_all)
    rng = np.random.default_rng(SEED)

    for ep in range(best_config["epochs"]):
        rng.shuffle(idx)
        for s in range(0, n_all, BATCH):
            batch_idx = idx[s:s+BATCH]
            t += 1
            grad_acc = {}
            for i in batch_idx:
                b = buckets_all[i]
                scores = W[b].sum(axis=0)
                probs = softmax(scores)
                probs[y[i]] -= 1.0
                for bucket in b:
                    if bucket not in grad_acc:
                        grad_acc[bucket] = probs.copy()
                    else:
                        grad_acc[bucket] += probs
            for bucket, g in grad_acc.items():
                g = g.astype(np.float32) / len(batch_idx) + best_config["l2"] * W[bucket]
                m[bucket] = beta1 * m[bucket] + (1 - beta1) * g
                v[bucket] = beta2 * v[bucket] + (1 - beta2) * (g * g)
                m_hat = m[bucket] / (1 - beta1 ** t)
                v_hat = v[bucket] / (1 - beta2 ** t)
                W[bucket] -= best_config["lr"] * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Header: magic, num_buckets, C, d, max_order (16)
    header = struct.pack("<5i", MAGIC, best_config["num_buckets"], C, d, 16)
    # Weight matrix row-major float32
    weight_bytes = W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + weight_bytes)


if __name__ == "__main__":
    main()
```

```c
/* label-hashngram infer.c
 * ./infer weights.bin in.rec N
 * Each input record: 16 bytes context. Output: 1 byte class index. */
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

/* FNV-1a 32-bit, identical to Python version */
static uint32_t fnv1a_32(const unsigned char *data, int len) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484E474C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_buckets = hd[1], C = hd[2], d = hd[3], max_order = hd[4];
    if (C < 1 || C > 256 || d != 16 || max_order != 16) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 20L + 4L * (long)num_buckets * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 5);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = (float *)malloc(C * sizeof(float));
    int *buckets = (int *)malloc(34 * sizeof(int)); /* max 1 bias + 16 ngrams + 16 unigrams = 33 */

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int nb = 0;
        buckets[nb++] = 0; /* bias bucket */
        /* n-grams of order 1..16 */
        for (int order = 1; order <= 16; order++) {
            uint32_t h = fnv1a_32(xi + 16 - order, order);
            buckets[nb++] = (int)(h % (uint32_t)num_buckets);
        }
        /* position-specific unigrams */
        for (int p = 0; p < 16; p++) {
            unsigned char pair[2] = {(unsigned char)p, xi[p]};
            uint32_t h = fnv1a_32(pair, 2);
            buckets[nb++] = (int)(h % (uint32_t)num_buckets);
        }
        /* unique-ify (small, so O(n^2) is fine) */
        for (int a = 0; a < nb; a++) {
            for (int b = a + 1; b < nb; b++) {
                if (buckets[a] == buckets[b]) {
                    buckets[b] = buckets[--nb];
                    b--;
                }
            }
        }

        memset(scores, 0, C * sizeof(float));
        for (int bi = 0; bi < nb; bi++) {
            const float *row = W + (long)buckets[bi] * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```