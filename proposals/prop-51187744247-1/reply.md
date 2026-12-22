```hypothesis
Family: label-hashngram — linear model over hashed n-gram features (lengths 1–6) with Adam optimization.
Why: Discriminative n-gram models (maxent) can outperform generative Kneser-Ney smoothing when given sufficient data; hashing enables large feature spaces without vocabulary overhead, capturing suffix patterns up to length 6 from the 16-byte context.
Failure signal: Dev accuracy ≤ 0.5157 (label-kn) or instructions/item > 50k, indicating hashing collisions or insufficient capacity hurt more than discriminative training helps.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
CONFIGS = [
    {"max_order": 4, "hash_size": 32768, "lr": 0.03, "l2": 1e-4, "epochs": 10, "batch": 256},
    {"max_order": 5, "hash_size": 65536, "lr": 0.01, "l2": 1e-5, "epochs": 15, "batch": 256},
    {"max_order": 6, "hash_size": 65536, "lr": 0.01, "l2": 1e-5, "epochs": 15, "batch": 256},
]

def fnv1a_hash(data, seed=0):
    h = 0x811c9dc5 ^ seed
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h

def get_ngram_hashes(context, max_order, hash_size):
    hashes = []
    for L in range(1, max_order + 1):
        if L <= len(context):
            ngram = context[-L:]
            h = fnv1a_hash(ngram) % hash_size
            hashes.append(h)
    return hashes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, config, rng):
    n, d = X.shape
    C = 65
    hash_size = config["hash_size"]
    max_order = config["max_order"]
    lr = config["lr"]
    l2 = config["l2"]
    epochs = config["epochs"]
    batch = config["batch"]

    W = rng.normal(0, 0.01, (hash_size, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    all_hashes = [get_ngram_hashes(X[i], max_order, hash_size) for i in range(n)]

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            scores = np.zeros((len(idx), C), np.float32)
            for ii, i in enumerate(idx):
                scores[ii] = b
                for h in all_hashes[i]:
                    scores[ii] += W[h]
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(len(idx)), y[idx]] -= 1.0
            probs /= len(idx)

            grad_W = np.zeros_like(W)
            grad_b = probs.sum(axis=0)
            for ii, i in enumerate(idx):
                for h in all_hashes[i]:
                    grad_W[h] += probs[ii]
            grad_W += l2 * W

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
            W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b

def evaluate(X, y, W, b, config):
    n = X.shape[0]
    hash_size = config["hash_size"]
    max_order = config["max_order"]
    correct = 0
    for i in range(n):
        hashes = get_ngram_hashes(X[i], max_order, hash_size)
        scores = b.copy()
        for h in hashes:
            scores += W[h]
        pred = np.argmax(scores)
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_config = None
    best_W, best_b = None, None

    for config in CONFIGS:
        W, b = train_model(X_train, y_train, config, rng)
        acc = evaluate(X_tune, y_tune, W, b, config)
        if acc > best_acc:
            best_acc = acc
            best_config = config
            best_W, best_b = W, b

    rng = np.random.default_rng(SEED)
    W, b = train_model(X, y, best_config, rng)

    magic = 0x484E4731
    out = struct.pack("<4i", magic, best_config["hash_size"], best_config["max_order"], C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static uint32_t fnv1a_hash(const unsigned char *data, size_t len) {
    uint32_t h = 0x811c9dc5;
    for (size_t i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wdata = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wdata;
    uint32_t magic = hd[0];
    if (magic != 0x484E4731) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int hash_size = hd[1];
    int max_order = hd[2];
    int C = hd[3];
    if (C < 1 || C > 256 || hash_size < 1 || max_order < 1 || max_order > 16) {
        fprintf(stderr, "bad weights: invalid params\n"); return 3;
    }
    long expected = 16 + 4L * ((long)hash_size * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(wdata + 16);
    const float *b = W + (long)hash_size * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    if (!scores) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memcpy(scores, b, C * sizeof(float));
        for (int L = 1; L <= max_order; L++) {
            const unsigned char *ngram = xi + 16 - L;
            uint32_t h = fnv1a_hash(ngram, L) % hash_size;
            const float *wrow = W + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += wrow[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```