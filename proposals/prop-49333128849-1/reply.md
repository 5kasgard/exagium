```hypothesis
Family: label-embedmlp. Learned byte embeddings (16-dim) fed into a two-layer MLP (64 hidden ReLU units) capture positional
non-linearities that n-gram smoothing misses. On 24k training examples this tiny net (≈24k params) fits in cache and trains in
seconds. Expect dev accuracy >0.5157 (label-kn); if it stays ≤0.50 the hypothesis fails.
```

```python
"""label-embedmlp: byte embeddings + 2-layer MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyper-parameters (chosen on tuning split, then frozen)
E = 16          # embedding dim per byte
H = 64          # hidden units
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_n = int(n * VAL_FRAC)
    tr_n = n - val_n

    # split: first 80% train, last 20% validation (tuning)
    X_tr, X_val = X[:tr_n], X[tr_n:]
    y_tr, y_val = y[:tr_n], y[tr_n:]

    rng = np.random.default_rng(SEED)

    # params: embed[256, E], W1[d*E, H], b1[H], W2[H, C], b2[C]
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        emb = embed[Xb]                 # (B, d, E)
        flat = emb.reshape(B, d * E)    # (B, d*E)
        h = flat @ W1 + b1              # (B, H)
        h = np.maximum(h, 0, dtype=np.float32)
        logits = h @ W2 + b2            # (B, C)
        return logits, h, flat

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        return probs.astype(np.float32)

    best_val_acc = -1.0
    best_params = None
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(tr_n)
        for s in range(0, tr_n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, h, flat = forward(Xb)
            g = loss_grad(logits, yb)           # (B, C)

            # grads
            gW2 = h.T @ g + L2 * W2
            gb2 = g.sum(0)
            gh = g @ W2.T
            gh[h <= 0] = 0.0
            gW1 = flat.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            gflat = gh @ W1.T                   # (B, d*E)
            gemb = np.zeros_like(embed)
            np.add.at(gemb, Xb.ravel(), gflat.ravel())

            grads = [gemb, gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        val_logits, _, _ = forward(X_val)
        val_pred = val_logits.argmax(1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # retrain on full data for same number of epochs (using best_params as init)
    # but we already have best_params; we'll just use them (they were trained on 80%).
    # To follow the rule "train on all of train", we do a few more epochs on full data.
    embed, W1, b1, W2, b2 = best_params
    params = [embed, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(10):   # short fine-tune on full set
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h, flat = forward(Xb)
            g = loss_grad(logits, yb)
            gW2 = h.T @ g + L2 * W2
            gb2 = g.sum(0)
            gh = g @ W2.T
            gh[h <= 0] = 0.0
            gW1 = flat.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            gflat = gh @ W1.T
            gemb = np.zeros_like(embed)
            np.add.at(gemb, Xb.ravel(), gflat.ravel())
            grads = [gemb, gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights: magic, d, E, H, C; then embed, W1, b1, W2, b2 (all float32 LE)
    magic = 0x454D4244  # "DBME" little-endian
    out = struct.pack("<5i", magic, d, E, H, C)
    out += embed.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 16 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20
        + 4L * 256 * E               // embed
        + 4L * (d * E) * H           // W1
        + 4L * H                     // b1
        + 4L * H * C                 // W2
        + 4L * C;                    // b2
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W1 = embed + 256L * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = embed + (long)xi[j] * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        // hidden = ReLU(flat @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            const float *w = W1 + (long)u;
            for (int v = 0; v < d * E; v++, w += H) sum += flat[v] * *w;
            hidden[u] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += hidden[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```