```hypothesis
Family: label-emblinear (factorized linear with per-position character embeddings).
Why: The 16-byte context uses only 65 possible characters; one-hot linear (label-linear) wastes capacity on 256×16 sparse inputs. Embedding each character into a low-dimensional space (D≈16–32) per position shares statistical strength across similar characters and reduces parameters, which should improve accuracy on the small (24k) training set. The model remains a single linear layer on summed embeddings, so inference is still a few dot products.
Failure signal: Dev accuracy ≤ 0.3375 (label-linear) indicates the factorization is too restrictive or the embedding dimension is poorly chosen.
```

```python
"""label-emblinear: factorized linear model with per-position character embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.03
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
SAMPLES = 600000
CANDIDATE_D = [8, 16, 32, 64]  # embedding dimensions to try on tuning split

MAGIC = 0x4C424D45  # "EMBL" little-endian
UNK_IDX = 65  # unknown character index (0..64 are known classes)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_mapping(class_chars):
    """Return array[256] mapping byte value -> class index (0..65)."""
    mp = np.full(256, UNK_IDX, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        mp[ord(ch)] = idx
    return mp


def to_indices(byte_seqs, mapping):
    """Convert list of 16-byte sequences to (n, 16) array of indices 0..65."""
    n = len(byte_seqs)
    arr = np.empty((n, 16), dtype=np.int64)
    for i, seq in enumerate(byte_seqs):
        arr[i] = mapping[np.frombuffer(seq, dtype=np.uint8)]
    return arr


def train_val_split(X, y, tune_frac=0.2):
    """Split last tune_frac for validation (file order)."""
    n = X.shape[0]
    t = int(n * (1 - tune_frac))
    return X[:t], y[:t], X[t:], y[t:]


def init_params(d, D, C, rng):
    """Initialize embeddings per position (d, 66, D), W (D, C), b (C)."""
    scale_e = math.sqrt(6.0 / 66)
    scale_w = math.sqrt(6.0 / D)
    E = (rng.uniform(-1, 1, (d, 66, D)) * scale_e).astype(np.float32)
    W = (rng.uniform(-1, 1, (D, C)) * scale_w).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    return E, W, b


def forward(E, W, b, X_idx):
    """X_idx: (batch, d) indices 0..65. Return logits (batch, C)."""
    batch, d = X_idx.shape
    acc = np.zeros((batch, E.shape[2]), dtype=np.float32)  # (batch, D)
    for j in range(d):
        acc += E[j, X_idx[:, j]]  # (batch, D)
    return acc @ W + b  # (batch, C)


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of loss w.r.t logits, shape (batch, C)."""
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)


def train_model(X_tr, y_tr, X_val, y_val, d, D, C, rng, epochs, batch, lr, l2):
    """Train with Adam, return (E, W, b, val_acc)."""
    E, W, b = init_params(d, D, C, rng)
    params = [E, W, b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    n = X_tr.shape[0]
    steps_per_epoch = max(1, n // batch)
    max_steps = min(epochs * steps_per_epoch, math.ceil(SAMPLES / batch))
    best_val = -1.0
    best_params = None
    for step in range(max_steps):
        idx = rng.permutation(n)[:batch]
        xb, yb = X_tr[idx], y_tr[idx]
        logits = forward(E, W, b, xb)
        g_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)  # (batch, C)
        # gradients
        acc = np.zeros((batch, D), dtype=np.float32)
        for j in range(d):
            acc += E[j, xb[:, j]]
        g_acc = g_logits @ W.T  # (batch, D)
        g_W = acc.T @ g_logits + l2 * W  # (D, C)
        g_b = g_logits.sum(axis=0) + l2 * b  # (C,)
        g_E = np.zeros_like(E)
        for j in range(d):
            # scatter-add g_acc into g_E[j] at positions xb[:, j]
            np.add.at(g_E[j], xb[:, j], g_acc)
        g_E += l2 * E
        grads = [g_E, g_W, g_b]
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] = beta1 * m[i] + (1 - beta1) * gr
            v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
            m_hat = m[i] / (1 - beta1 ** t)
            v_hat = v[i] / (1 - beta2 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # validate periodically
        if step % steps_per_epoch == 0:
            val_logits = forward(E, W, b, X_val)
            val_acc = accuracy(val_logits, y_val)
            if val_acc > best_val:
                best_val = val_acc
                best_params = [p.copy() for p in params]
    if best_params is None:
        best_params = params
        val_logits = forward(E, W, b, X_val)
        best_val = accuracy(val_logits, y_val)
    return best_params[0], best_params[1], best_params[2], best_val


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]  # 65
    class_chars = card["class_chars"]
    mapping = build_mapping(class_chars)

    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X_idx = to_indices(X_bytes, mapping)
    y_idx = np.array([mapping[r[0]] for r in y_bytes], dtype=np.int64)

    # Split tuning (last 20%)
    X_tr, y_tr, X_val, y_val = train_val_split(X_idx, y_idx)

    rng = np.random.default_rng(SEED)
    best_D = CANDIDATE_D[0]
    best_val_acc = -1.0
    best_E = best_W = best_b = None

    for D in CANDIDATE_D:
        E, W, b, val_acc = train_model(X_tr, y_tr, X_val, y_val, d, D, C, rng,
                                       MAX_EPOCHS, BATCH, LR, L2)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_D = D
            best_E, best_W, best_b = E, W, b

    # Retrain on full data with best_D
    rng_full = np.random.default_rng(SEED)
    E, W, b, _ = train_model(X_idx, y_idx, X_val[:1], y_val[:1], d, best_D, C, rng_full,
                             MAX_EPOCHS, BATCH, LR, L2)

    # Pack weights.bin
    # Header: magic, d, D, C (4 int32)
    # Mapping: 256 bytes (uint8)
    # Embeddings: d * 66 * D float32 (row-major: position, char, dim)
    # W: D * C float32
    # b: C float32
    header = struct.pack("<4i", MAGIC, d, best_D, C)
    map_bytes = mapping.astype(np.uint8).tobytes()
    emb_bytes = best_E.astype("<f4").tobytes()
    W_bytes = best_W.astype("<f4").tobytes()
    b_bytes = best_b.astype("<f4").tobytes()
    out = header + map_bytes + emb_bytes + W_bytes + b_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emblinear inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic(0x4C424D45), d, D, C (int32), map[256] (uint8),
 *   E[d][66][D] (float32), W[D][C] (float32), b[C] (float32). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 + 256) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4C424D45) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D <= 0 || D > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    const unsigned char *map = wb + 16;
    const float *E = (const float *)(map + 256);
    long expected = 16 + 256 + 4L * ((long)d * 66 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *W = E + (long)d * 66 * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = calloc(D, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(acc, 0, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            int idx = map[xi[j]];
            const float *e = E + ((long)j * 66 + idx) * D;
            for (int u = 0; u < D; u++) acc[u] += e[u];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int u = 0; u < D; u++) sum += acc[u] * W[(long)u * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(acc); free(scores);
    return 0;
}
```