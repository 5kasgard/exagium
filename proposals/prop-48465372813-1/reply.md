```hypothesis
Family: label-embmlp (positional embedding + 1-hidden-layer MLP).
Why: Character-level language modeling benefits from distributed representations of context bytes; positional embeddings capture location-specific patterns (e.g., start-of-word) while a hidden layer models nonlinear interactions. This should close the gap to Kneser-Ney (0.5157) by learning soft n-gram features without explicit counting.
Failure signal: If dev accuracy stays below 0.45 or inference cost exceeds label-gbdt (130k Ir/item), the architecture is too weak or too heavy for this context window.
```

```python
"""label-embmlp: positional embedding + 1-hidden-layer ReLU MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only. Hyperparameters chosen on last 20% of train.in (tuning split)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid searched on tuning split
GRID = [
    {"D": 16, "H": 64, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 50},
    {"D": 24, "H": 96, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 50},
    {"D": 32, "H": 128, "lr": 2e-3, "L2": 1e-4, "batch": 128, "epochs": 40},
]
SEED = 1
MAGIC = 0x454D424D  # 'EMBM' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y, C):
    E, W1, b1, W2, b2 = params
    n = X.shape[0]
    d = X.shape[1]
    acc = 0
    for s in range(0, n, 1024):
        idx = slice(s, min(s + 1024, n))
        xb = X[idx]
        emb = E[xb, np.arange(d)]          # (B, d, D)
        h = emb.reshape(len(xb), -1) @ W1 + b1
        h = np.maximum(h, 0)
        logits = h @ W2 + b2
        pred = logits.argmax(1)
        acc += (pred == y[idx]).sum()
    return acc / n


def train_one(Xtr, ytr, Xva, yva, C, hp, rng):
    n, d = Xtr.shape
    D, H = hp["D"], hp["H"]
    # init
    E = rng.uniform(-0.1, 0.1, (d, 256, D)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    lr, L2, batch, epochs = hp["lr"], hp["L2"], hp["batch"], hp["epochs"]
    t = 0
    best_va, best_params = -1.0, None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = Xtr[idx], ytr[idx]
            B = len(yb)
            # forward
            emb = E[xb, np.arange(d)]                 # (B, d, D)
            flat = emb.reshape(B, -1)                 # (B, d*D)
            h_pre = flat @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B
            # backward
            gW2 = h.T @ probs + L2 * W2
            gb2 = probs.sum(0)
            gh = probs @ W2.T
            gh[h_pre <= 0] = 0.0
            gW1 = flat.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            gflat = gh @ W1.T                         # (B, d*D)
            gE = np.zeros_like(E)
            for j in range(d):
                np.add.at(gE[j], xb[:, j], gflat[:, j*D:(j+1)*D])
            gE += L2 * E
            grads = [gE, gW1, gb1, gW2, gb2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        va = accuracy(params, Xva, yva, C)
        if va > best_va:
            best_va, best_params = va, [p.copy() for p in params]
    return best_va, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # split tuning (last 20%)
    n = len(X)
    split = int(0.8 * n)
    Xtr, ytr = X[:split], y[:split]
    Xva, yva = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_hp, best_va, best_params = None, -1.0, None
    for hp in GRID:
        va, params = train_one(Xtr, ytr, Xva, yva, C, hp, rng)
        if va > best_va:
            best_va, best_hp, best_params = va, hp, params
    # retrain on full data with best hp
    rng = np.random.default_rng(SEED)
    _, final_params = train_one(X, y, X[:1], y[:1], C, best_hp, rng)  # dummy validation
    E, W1, b1, W2, b2 = final_params

    # pack weights: magic, d, D, H, C; then E[d][256][D], W1[d*D][H], b1[H], W2[H][C], b2[C]
    d, D, H = X.shape[1], best_hp["D"], best_hp["H"]
    out = struct.pack("<5i", MAGIC, d, D, H, C)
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
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D424D, d, D, H, C
 *   float32 E[d][256][D]
 *   float32 W1[d*D][H], b1[H]
 *   float32 W2[H][C], b2[C] */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 256 * D * 4
        + (size_t)d * D * H * 4 + (size_t)H * 4
        + (size_t)H * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + (size_t)d * 256 * D;
    const float *b1 = W1 + (size_t)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *emb_flat = malloc(sizeof(float) * d * D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed: concat E[j][xi[j]] for j=0..d-1
        for (int j = 0; j < d; j++) {
            const float *src = E + ((size_t)j * 256 + xi[j]) * D;
            memcpy(emb_flat + j * D, src, D * sizeof(float));
        }

        // hidden = ReLU(emb_flat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int m = 0; m < d * D; m++) sum += emb_flat[m] * W1[(size_t)m * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```