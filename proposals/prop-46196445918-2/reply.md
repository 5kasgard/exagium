```hypothesis
The label-hashbigram family adds hashed bigram features to the linear one-hot baseline.  
Character-level language modeling benefits from local interactions (e.g., "th", "he"); a linear model on independent bytes cannot capture these.  
Hashing bigrams into a fixed-size table (tuned on the last 20% of train) adds few parameters and little inference overhead.  
If dev accuracy does not surpass label-linear (0.3375) or instructions per item increase by >50%, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (same as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
# Grid search over hash sizes (tuning split)
HASH_CANDIDATES = [2048, 4096, 8192, 16384]
GRID_EPOCHS = 10  # quick evaluation on tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_base_encodings(X, types):
    """Return list of encoding matrices E_j (256 x nvals_j) and total base dimension."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j]
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(v)
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc

def train_model(Z_base, y, H_hash, epochs, rng, W_base_init=None, W_hash_init=None, b_init=None):
    """Train on given data (Z_base: n x k_base, y: n) with hash size H_hash.
       Returns (W_base, W_hash, b)."""
    n, k_base = Z_base.shape
    C = 65
    # Initialize parameters
    if W_base_init is None:
        W_base = (rng.uniform(-1, 1, (k_base, C)) * math.sqrt(6.0 / k_base)).astype(np.float32)
    else:
        W_base = W_base_init.copy()
    if W_hash_init is None:
        W_hash = (rng.uniform(-1, 1, (H_hash, C)) * math.sqrt(6.0 / H_hash)).astype(np.float32)
    else:
        W_hash = W_hash_init.copy()
    if b_init is None:
        b = np.zeros(C, dtype=np.float32)
    else:
        b = b_init.copy()

    # Adam state
    m_base, v_base = np.zeros_like(W_base), np.zeros_like(W_base)
    m_hash, v_hash = np.zeros_like(W_hash), np.zeros_like(W_hash)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]          # (B, 16) uint8
            y_batch = y[idx]
            B = len(idx)

            # Forward
            scores = b + Z_base[idx] @ W_base   # (B, C)
            # Add bigram hash contributions
            for j in range(15):
                h = (X_batch[:, j].astype(np.uint32) * 256 + X_batch[:, j+1]) % H_hash
                scores += W_hash[h]

            # Softmax gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            grad = (probs / B).astype(np.float32)   # (B, C)

            # Gradients
            grad_b = grad.sum(axis=0)
            grad_W_base = Z_base[idx].T @ grad + L2 * W_base
            grad_W_hash = np.zeros_like(W_hash)
            for j in range(15):
                h = (X_batch[:, j].astype(np.uint32) * 256 + X_batch[:, j+1]) % H_hash
                np.add.at(grad_W_hash, h, grad)
            grad_W_hash += L2 * W_hash

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            for param, grad, m, v in [
                (W_base, grad_W_base, m_base, v_base),
                (W_hash, grad_W_hash, m_hash, v_hash),
                (b, grad_b, m_b, v_b)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    return W_base, W_hash, b

def evaluate(Z_base, X, y, H_hash, W_base, W_hash, b):
    """Return accuracy on given data."""
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        idx = slice(s, min(s + BATCH, n))
        X_batch = X[idx]
        y_batch = y[idx]
        B = X_batch.shape[0]
        scores = b + Z_base[idx] @ W_base
        for j in range(15):
            h = (X_batch[:, j].astype(np.uint32) * 256 + X_batch[:, j+1]) % H_hash
            scores += W_hash[h]
        pred = scores.argmax(axis=1)
        correct += (pred == y_batch).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    types = card["input"]["types"]
    C = card["classes"]

    rng = np.random.default_rng(SEED)

    # Build base encodings (same for all hash sizes)
    enc = build_base_encodings(X, types)
    Z_base_list = [E[X[:, j]] for j, E in enumerate(enc)]
    Z_base = np.concatenate(Z_base_list, axis=1).astype(np.float32)   # (n, k_base)
    k_base = Z_base.shape[1]

    # Split: last 20% for tuning
    n_tune = n // 5
    train_idx = np.arange(n - n_tune)
    tune_idx = np.arange(n - n_tune, n)
    Z_base_train, y_train = Z_base[train_idx], y[train_idx]
    Z_base_tune, y_tune = Z_base[tune_idx], y[tune_idx]
    X_train, X_tune = X[train_idx], X[tune_idx]

    # Grid search over hash sizes
    best_H, best_acc = HASH_CANDIDATES[0], -1.0
    for H_hash in HASH_CANDIDATES:
        W_base, W_hash, b = train_model(Z_base_train, y_train, H_hash, GRID_EPOCHS, rng)
        acc = evaluate(Z_base_tune, X_tune, y_tune, H_hash, W_base, W_hash, b)
        print(f"H={H_hash} tune_acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc, best_H = acc, H_hash

    print(f"Selected H={best_H}", file=sys.stderr)

    # Retrain on full data with best H
    full_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_base, W_hash, b = train_model(Z_base, y, best_H, full_epochs, rng)

    # Export weights
    # Compute T for base features: T_j = E_j @ W_base[offset:offset+nvals_j]
    T_list = []
    off = 0
    for E in enc:
        nvals = E.shape[1]
        T_j = (E.astype(np.float32) @ W_base[off:off + nvals]).astype(np.float32)  # (256, C)
        T_list.append(T_j)
        off += nvals
    T_stack = np.stack(T_list)   # (d, 256, C)

    magic = 0x48424731  # "HBG1"
    d = X.shape[1]
    H_hash = best_H
    out = struct.pack("<4i", magic, d, H_hash, C)
    out += T_stack.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W_hash.astype("<f4").tobytes()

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
    if (nw < 16 || hd[0] != 0x48424731) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H_hash = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16L + 4L * d * 256 * C + 4L * C + 4L * H_hash * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);                     // [d][256][C]
    const float *bias = T + (long)d * 256 * C;                    // [C]
    const float *W_hash = bias + C;                               // [H_hash][C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(scores, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }
        for (int j = 0; j < d - 1; j++) {
            uint32_t h = (xi[j] * 256u + xi[j + 1]) % (uint32_t)H_hash;
            const float *w = W_hash + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```