```hypothesis
A fast log-linear model over hashed character n-grams (orders 1–4) with a small ReLU hidden layer.
It captures subword patterns better than fixed-order Kneser-Ney while staying lightweight.
If dev accuracy ≤ 0.5157 or inference cost ≥ label-kn, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (tuned on last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAX_NGRAM = 4
CONTEXT_LEN = 16

# Tuning grid (eval on last 20%, then retrain on all)
GRID = [
    {"D": 16, "H": 32, "buckets": 1 << 17},
    {"D": 32, "H": 64, "buckets": 1 << 18},
    {"D": 64, "H": 128, "buckets": 1 << 19},
]
TUNE_EPOCHS = 5
FINAL_EPOCHS_MULT = 1.0  # will use min(MAX_EPOCHS, ceil(SAMPLES/n))

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fnv1a_64(buf):
    h = 0xcbf29ce484222325
    for b in buf:
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h

def ngram_buckets(seq, max_ngram, num_buckets):
    """Return list of bucket indices for all n-grams (1..max_ngram) in seq."""
    buckets = []
    L = len(seq)
    for i in range(L):
        for n in range(1, min(max_ngram, L - i) + 1):
            h = fnv1a_64(seq[i:i+n])
            buckets.append(h % num_buckets)
    return buckets

def build_batch(X, idx, num_buckets, max_ngram):
    """Return (sum_emb_indices, targets) for a batch."""
    # We'll accumulate embedding indices per example.
    batch_buckets = [ngram_buckets(X[i], max_ngram, num_buckets) for i in idx]
    return batch_buckets

def forward(buckets_list, emb, W1, b1, W2, b2, D, H, C):
    """Compute logits for a batch given bucket lists."""
    n = len(buckets_list)
    # sum embeddings
    sum_emb = np.zeros((n, D), np.float32)
    for i, bk in enumerate(buckets_list):
        if bk:
            sum_emb[i] = emb[bk].sum(axis=0)
    # hidden layer
    hidden = np.maximum(sum_emb @ W1 + b1, 0, dtype=np.float32)
    # output
    logits = hidden @ W2 + b2
    return logits

def softmax_grad(logits, y):
    """Return gradient of cross-entropy w.r.t logits."""
    m = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(m), y] -= 1.0
    return probs / m

def adam_update(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def train_model(X, y, cfg, epochs, rng):
    n = X.shape[0]
    D, H, C = cfg["D"], cfg["H"], 65
    num_buckets = cfg["buckets"]
    # init
    emb = rng.uniform(-0.1, 0.1, (num_buckets, D)).astype(np.float32)
    W1 = rng.uniform(-1, 1, (D, H)).astype(np.float32) * np.sqrt(6.0 / D)
    b1 = np.zeros(H, np.float32)
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * np.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            buckets_list = build_batch(X, idx, num_buckets, MAX_NGRAM)
            logits = forward(buckets_list, emb, W1, b1, W2, b2, D, H, C)
            g_logits = softmax_grad(logits, y[idx])
            # backprop
            hidden = np.maximum(np.zeros((len(idx), H)), 0)  # placeholder, recompute
            sum_emb = np.zeros((len(idx), D), np.float32)
            for i, bk in enumerate(buckets_list):
                if bk:
                    sum_emb[i] = emb[bk].sum(axis=0)
            hidden = np.maximum(sum_emb @ W1 + b1, 0, dtype=np.float32)
            # gradients
            g_W2 = hidden.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_hidden = g_logits @ W2.T
            g_hidden[hidden == 0] = 0  # ReLU grad
            g_W1 = sum_emb.T @ g_hidden + L2 * W1
            g_b1 = g_hidden.sum(axis=0)
            # embedding grads
            g_emb = np.zeros_like(emb)
            for i, bk in enumerate(buckets_list):
                for b in bk:
                    g_emb[b] += g_hidden[i] @ W1.T + L2 * emb[b]
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            adam_update(params, grads, state, t, LR)
    return params

def evaluate(X, y, params, cfg):
    D, H, C = cfg["D"], cfg["H"], 65
    num_buckets = cfg["buckets"]
    emb, W1, b1, W2, b2 = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        idx = slice(s, min(s+BATCH, n))
        buckets_list = build_batch(X, np.arange(idx.start, idx.stop), num_buckets, MAX_NGRAM)
        logits = forward(buckets_list, emb, W1, b1, W2, b2, D, H, C)
        pred = logits.argmax(axis=1)
        correct += (pred == y[idx]).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 65
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_cfg = None
    best_acc = -1.0
    for cfg in GRID:
        print(f"Tuning {cfg}", file=sys.stderr)
        params = train_model(X_train, y_train, cfg, TUNE_EPOCHS, rng)
        acc = evaluate(X_val, y_val, params, cfg)
        print(f"  val acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg

    print(f"Best config: {best_cfg} (val acc={best_acc:.4f})", file=sys.stderr)
    # retrain on all data
    final_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    params = train_model(X, y, best_cfg, final_epochs, rng)

    # save weights
    D, H, num_buckets = best_cfg["D"], best_cfg["H"], best_cfg["buckets"]
    emb, W1, b1, W2, b2 = params
    magic = 0x4E474D4C  # "NGML"
    version = 1
    header = struct.pack("<8I", magic, version, num_buckets, D, H, C, MAX_NGRAM, CONTEXT_LEN)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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

static uint64_t fnv1a_64(const unsigned char *buf, int len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 32 || hd[0] != 0x4E474D4C || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t num_buckets = hd[2], D = hd[3], H = hd[4], C = hd[5], max_ngram = hd[6], context_len = hd[7];
    if (C != 65 || context_len != 16 || max_ngram > 4) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 32
        + (size_t)num_buckets * D * 4
        + (size_t)D * H * 4
        + (size_t)H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(wb + 32);
    const float *W1 = emb + (size_t)num_buckets * D;
    const float *b1 = W1 + (size_t)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    uint32_t *buckets = malloc(sizeof(uint32_t) * 58); // max ngrams for 16 bytes, orders 1..4 = 58

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != context_len) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, context_len); return 3; }

        // extract n-gram buckets
        int nb = 0;
        for (int start = 0; start < context_len; start++) {
            for (int len = 1; len <= max_ngram && start + len <= context_len; len++) {
                buckets[nb++] = fnv1a_64(xi + start, len) % num_buckets;
            }
        }

        // sum embeddings
        memset(sum_emb, 0, sizeof(float) * D);
        for (int b = 0; b < nb; b++) {
            const float *e = emb + (size_t)buckets[b] * D;
            for (int d = 0; d < D; d++) sum_emb[d] += e[d];
        }

        // hidden layer
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int d = 0; d < D; d++) acc += sum_emb[d] * W1[(size_t)d * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```