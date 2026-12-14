```hypothesis
Neural n-gram embeddings (FastText-style): hash all n-grams (orders 1–4) from the 16-byte context into a shared embedding table, sum them, and predict next character with a linear layer. This preserves the explicit n-gram counting that makes Kneser-Ney strong, while learning distributed representations that generalize to unseen n-grams and optimal context weighting via gradient descent. Trains in seconds with NumPy; inference is a few hundred FLOPs/item. Beats label-kn (0.5157) on dev or the approach fails to improve over explicit counting + discounting.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
B = 20000          # hash buckets
D = 64             # embedding dimension
MAX_ORDER = 4      # max n-gram order
LR = 0.03          # Adam learning rate
EPOCHS = 8         # epochs on full train
BATCH = 256        # minibatch size
SEED = 1           # deterministic seed
L2 = 1e-5          # weight decay

FNV_OFFSET = 2166136261
FNV_PRIME = 16777619
MAGIC = 0x4E47524D  # 'MRGN' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fnv1a(order, ngram_bytes):
    h = FNV_OFFSET
    h ^= order
    h = (h * FNV_PRIME) & 0xffffffff
    for b in ngram_bytes:
        h ^= b
        h = (h * FNV_PRIME) & 0xffffffff
    return h

def compute_buckets(X, max_order, B):
    """X: (n, 16) uint8 -> list of bucket-index arrays (variable length)."""
    n = X.shape[0]
    all_buckets = []
    for i in range(n):
        x = X[i]
        buckets = []
        for order in range(1, max_order + 1):
            for start in range(0, 17 - order):
                ngram = x[start:start + order]
                h = fnv1a(order, ngram)
                buckets.append(h % B)
        all_buckets.append(np.array(buckets, dtype=np.int32))
    return all_buckets

def forward(emb, W_out, b_out, bucket_batch):
    """bucket_batch: list of 1D int32 arrays. Returns logits (batch, C)."""
    batch_size = len(bucket_batch)
    h = np.zeros((batch_size, D), np.float32)
    for i, buckets in enumerate(bucket_batch):
        h[i] = emb[buckets].sum(axis=0)
    return h @ W_out + b_out

def softmax_cross_entropy_grad(logits, y):
    """logits (batch, C), y (batch,) -> grad_logits (batch, C), loss."""
    batch_size = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch_size), y] -= 1.0
    grad = probs / batch_size
    loss = -np.log(probs[np.arange(batch_size), y] + 1e-12).mean()
    return grad.astype(np.float32), loss

def adam_step(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m[:] = beta1 * m + (1 - beta1) * g
        v[:] = beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(emb, W_out, b_out, bucket_list, y, batch_size=1024):
    n = len(y)
    correct = 0
    for i in range(0, n, batch_size):
        logits = forward(emb, W_out, b_out, bucket_list[i:i+batch_size])
        pred = logits.argmax(axis=1)
        correct += (pred == y[i:i+batch_size]).sum()
    return correct / n

def train_on_split(X, y, bucket_list, idx, rng, epochs):
    n = len(idx)
    emb = rng.normal(0, 0.01, (B, D)).astype(np.float32)
    W_out = rng.normal(0, 0.01, (D, 65)).astype(np.float32)
    b_out = np.zeros(65, np.float32)
    params = [emb, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = idx[order[s:s+BATCH]]
            t += 1
            logits = forward(emb, W_out, b_out, [bucket_list[i] for i in batch_idx])
            grad_logits, _ = softmax_cross_entropy_grad(logits, y[batch_idx])
            # backprop
            h = np.zeros((len(batch_idx), D), np.float32)
            for bi, i in enumerate(batch_idx):
                h[bi] = emb[bucket_list[i]].sum(axis=0)
            grad_W_out = h.T @ grad_logits + L2 * W_out
            grad_b_out = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W_out.T
            grad_emb = np.zeros_like(emb)
            for bi, i in enumerate(batch_idx):
                np.add.at(grad_emb, bucket_list[i], grad_h[bi])
            grad_emb += L2 * emb
            adam_step(params, [grad_emb, grad_W_out, grad_b_out], state, t, LR)
    return emb, W_out, b_out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["classes"] == 65 and card["input"]["bytes"] == 16
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    assert n == 24000

    # Precompute buckets for all examples
    print("Precomputing n-gram buckets...", file=sys.stderr)
    all_buckets = compute_buckets(X, MAX_ORDER, B)

    # Split: last 20% for tuning
    split = int(0.8 * n)
    train_idx = np.arange(split)
    tune_idx = np.arange(split, n)

    rng = np.random.default_rng(SEED)

    # Small grid search on tuning split
    configs = [
        {"B": 10000, "D": 32, "MAX_ORDER": 3, "LR": 0.03, "EPOCHS": 6},
        {"B": 20000, "D": 64, "MAX_ORDER": 4, "LR": 0.03, "EPOCHS": 8},
        {"B": 50000, "D": 32, "MAX_ORDER": 4, "LR": 0.02, "EPOCHS": 8},
    ]
    best_acc = -1
    best_cfg = None
    best_weights = None
    global B, D, MAX_ORDER, LR, EPOCHS
    for cfg in configs:
        B, D, MAX_ORDER, LR, EPOCHS = cfg["B"], cfg["D"], cfg["MAX_ORDER"], cfg["LR"], cfg["EPOCHS"]
        print(f"Trying {cfg}...", file=sys.stderr)
        all_buckets = compute_buckets(X, MAX_ORDER, B)
        emb, W_out, b_out = train_on_split(X, y, all_buckets, train_idx, rng, EPOCHS)
        acc = evaluate(emb, W_out, b_out, [all_buckets[i] for i in tune_idx], y[tune_idx])
        print(f"  tune acc: {acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg.copy()
            best_weights = (emb.copy(), W_out.copy(), b_out.copy())

    print(f"Best config: {best_cfg}, acc={best_acc:.4f}", file=sys.stderr)
    B, D, MAX_ORDER, LR, EPOCHS = best_cfg["B"], best_cfg["D"], best_cfg["MAX_ORDER"], best_cfg["LR"], best_cfg["EPOCHS"]
    all_buckets = compute_buckets(X, MAX_ORDER, B)
    emb, W_out, b_out = train_on_split(X, y, all_buckets, np.arange(n), rng, EPOCHS)

    # Pack weights.bin
    # header: magic, B, D, C, MAX_ORDER (5 int32)
    # emb: B*D float32
    # W_out: D*C float32
    # b_out: C float32
    C = 65
    header = struct.pack("<5i", MAGIC, B, D, C, MAX_ORDER)
    out = header + emb.astype("<f4").tobytes() + W_out.astype("<f4").tobytes() + b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)
    print(f"Written {len(out)} bytes", file=sys.stderr)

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
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static uint32_t fnv1a(int order, const unsigned char *data, int len) {
    uint32_t h = 2166136261u;
    h ^= (uint32_t)order;
    h *= 16777619u;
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
    if (nw < 20 || hd[0] != 0x4E47524D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int B = hd[1], D = hd[2], C = hd[3], MAX_ORDER = hd[4];
    if (B <= 0 || D <= 0 || C != 65 || MAX_ORDER < 1 || MAX_ORDER > 5) {
        fprintf(stderr, "bad weights header\n"); return 3; }
    size_t exp = 20 + (size_t)B * D * 4 + (size_t)D * C * 4 + (size_t)C * 4;
    if (nw != (long)exp) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_out = emb + (size_t)B * D;
    const float *b_out = W_out + (size_t)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = calloc(D, sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(acc, 0, D * sizeof(float));
        for (int order = 1; order <= MAX_ORDER; order++) {
            for (int start = 0; start <= 16 - order; start++) {
                uint32_t h = fnv1a(order, xi + start, order) % (uint32_t)B;
                const float *e = emb + (size_t)h * D;
                for (int d = 0; d < D; d++) acc[d] += e[d];
            }
        }
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int d = 0; d < D; d++) sum += acc[d] * W_out[(size_t)d * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```