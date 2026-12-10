```hypothesis
Family: label-embed (feedforward neural net with shared character embeddings).
Why: Character embeddings capture similarities (e.g., vowels, consonants) and the hidden layer models interactions across the 16-byte context, outperforming n-gram counting methods like Kneser-Ney which suffer from data sparsity at higher orders.
Failure: If dev accuracy does not exceed 0.5157 (label-kn), the hypothesis is wrong.
```

```python
"""Feedforward neural net with shared character embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: 16 context positions -> shared embedding (65 vocab, emb_dim) -> concat (16*emb_dim)
-> ReLU hidden layer (H) -> output (65). Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)).
Hyperparameters (emb_dim, H) chosen on last 20% of train.in (tuning split), then retrained on all.
Weights format: int32 magic 0x454D4244, d=16, emb_dim, H, C=65; float32 E[65*emb_dim], W1[16*emb_dim*H], b1[H], W2[H*65], b2[65]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
EMB_GRID = [16, 32, 64]
H_GRID   = [64, 128, 256]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_mapping(class_chars):
    """Map byte value (0-255) to class index 0..64."""
    mp = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        mp[ord(ch)] = idx
    return mp

def train_eval(X_tr, y_tr, X_va, y_va, emb_dim, H, C, rng):
    n, d = X_tr.shape
    # init
    E = (rng.uniform(-1, 1, (C, emb_dim)) * math.sqrt(6.0 / C)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * emb_dim, H)) * math.sqrt(6.0 / (d * emb_dim))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            emb = E[xb]                     # (B, d, emb_dim)
            flat = emb.reshape(len(idx), -1) # (B, d*emb_dim)
            h = np.maximum(flat @ W1 + b1, 0)
            logits = h @ W2 + b2
            # loss gradient (cross-entropy)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # backward
            gW2 = h.T @ probs + L2 * W2
            gb2 = probs.sum(0)
            gh = probs @ W2.T * (h > 0)
            gW1 = flat.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            gflat = gh @ W1.T
            # embedding gradient
            gE = np.zeros_like(E)
            gE_flat = gflat.reshape(len(idx), d, emb_dim)
            np.add.at(gE, xb, gE_flat)
            grads = [gE, gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    emb_va = E[X_va].reshape(len(X_va), -1)
    h_va = np.maximum(emb_va @ W1 + b1, 0)
    logits_va = h_va @ W2 + b2
    pred = logits_va.argmax(axis=1)
    acc = (pred == y_va).mean()
    return acc, params

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    C = card["classes"]
    d = card["input"]["bytes"]
    mapping = build_mapping(class_chars)

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # map input bytes to class indices
    X = mapping[X_bytes]
    assert (X >= 0).all(), "unknown byte in training input"

    n = len(X)
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_cfg = -1, None, None
    for emb_dim in EMB_GRID:
        for H in H_GRID:
            acc, params = train_eval(X_tr, y_tr, X_va, y_va, emb_dim, H, C, rng)
            if acc > best_acc:
                best_acc, best_params, best_cfg = acc, params, (emb_dim, H)
            print(f"emb_dim={emb_dim} H={H} val_acc={acc:.4f}", file=sys.stderr)

    # retrain on full data with best config
    emb_dim, H = best_cfg
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    _, final_params = train_eval(X, y, X[:1], y[:1], emb_dim, H, C, rng)  # dummy val
    E, W1, b1, W2, b2 = final_params

    # pack weights
    magic = 0x454D4244  # 'EMBD' little-endian
    out = struct.pack("<5i", magic, d, emb_dim, H, C)
    out += E.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Feedforward net with shared embeddings for next-char prediction.
 * ./infer weights.bin in.rec N
 * Input record: 16 raw bytes (tinyshakespeare chars). Output: 1 byte class index (0..64). */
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

/* Hardcoded mapping from byte value to class index (0..64) for tinyshakespeare. */
static void build_map(int *map) {
    for (int i = 0; i < 256; i++) map[i] = 0;
    const char *chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 65; i++) map[(unsigned char)chars[i]] = i;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || emb_dim <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)C * emb_dim + (long)d * emb_dim * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + (long)C * emb_dim;
    const float *b1 = W1 + (long)d * emb_dim * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    int map[256]; build_map(map);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * emb_dim);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* embed */
        for (int j = 0; j < d; j++) {
            int idx = map[xi[j]];
            const float *e = E + (long)idx * emb_dim;
            memcpy(emb_concat + j * emb_dim, e, sizeof(float) * emb_dim);
        }
        /* hidden layer */
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * emb_dim; v++) sum += emb_concat[v] * W1[(long)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        /* output */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```