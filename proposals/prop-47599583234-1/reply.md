```hypothesis
Family: label-embedmlp (character embedding + 2-layer MLP).
Why: 16-byte context is ideal for learned embeddings (256→16) + 128/64 ReLU layers, capturing compositional patterns Kneser-Ney misses. Dense matmuls are faster than KN's branchy n-gram lookups.
Failure: Dev accuracy ≤0.515 (KN) or tuning/dev gap >0.05 (overfit).
```

```python
import json, math, struct, sys

import numpy as np

E = 16
H1 = 128
H2 = 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    n = len(X)
    split = int(n * 0.8)
    X_tr, X_tu = X[:split], X[split:]
    y_tr, y_tu = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H1)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [embed, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb, embed, W1, b1, W2, b2, W3, b3):
        batch = xb.shape[0]
        x_emb = embed[xb].reshape(batch, d * E)
        h1 = np.maximum(x_emb @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        logits = h2 @ W3 + b3
        return logits, h1, h2, x_emb

    def grad_ce(logits, yy):
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    best_acc, best_ep, best_params = 0, 0, None
    n_tr = len(X_tr)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))

    for ep in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, h1, h2, x_emb = forward(xb, embed, W1, b1, W2, b2, W3, b3)
            g = grad_ce(logits, yb)

            gW3 = h2.T @ g + L2 * W3; gb3 = g.sum(0)
            gh2 = (g @ W3.T) * (h2 > 0)
            gW2 = h1.T @ gh2 + L2 * W2; gb2 = gh2.sum(0)
            gh1 = (gh2 @ W2.T) * (h1 > 0)
            gW1 = x_emb.T @ gh1 + L2 * W1; gb1 = gh1.sum(0)
            gx_emb = (gh1 @ W1.T).reshape(len(yb), d, E)
            gemb = np.zeros_like(embed)
            for j in range(d):
                np.add.at(gemb, xb[:, j], gx_emb[:, j])

            grads = [gemb, gW1, gb1, gW2, gb2, gW3, gb3]
            t = ep * (n_tr // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

        logits_tu, _, _, _ = forward(X_tu, embed, W1, b1, W2, b2, W3, b3)
        acc = (logits_tu.argmax(1) == y_tu).mean()
        if acc > best_acc:
            best_acc, best_ep = acc, ep
            best_params = [p.copy() for p in params]

    # Retrain on full data for best_ep+1 epochs
    rng = np.random.default_rng(SEED)
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H1)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [embed, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    for ep in range(best_ep + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, h1, h2, x_emb = forward(xb, embed, W1, b1, W2, b2, W3, b3)
            g = grad_ce(logits, yb)

            gW3 = h2.T @ g + L2 * W3; gb3 = g.sum(0)
            gh2 = (g @ W3.T) * (h2 > 0)
            gW2 = h1.T @ gh2 + L2 * W2; gb2 = gh2.sum(0)
            gh1 = (gh2 @ W2.T) * (h1 > 0)
            gW1 = x_emb.T @ gh1 + L2 * W1; gb1 = gh1.sum(0)
            gx_emb = (gh1 @ W1.T).reshape(len(yb), d, E)
            gemb = np.zeros_like(embed)
            for j in range(d):
                np.add.at(gemb, xb[:, j], gx_emb[:, j])

            grads = [gemb, gW1, gb1, gW2, gb2, gW3, gb3]
            t = ep * (n // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    magic = 0x454D4244
    out = struct.pack("<6i", magic, d, E, H1, H2, C)
    out += embed.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24 + 4L*(256L*E + (long)d*E*H1 + H1 + (long)H1*H2 + H2 + (long)H2*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *W1 = embed + 256L*E;
    const float *b1 = W1 + (long)d*E*H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1*H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * d * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++)
            memcpy(x_emb + j*E, embed + (long)xi[j]*E, E*sizeof(float));

        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d*E; v++) sum += x_emb[v] * W1[(long)v*H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(long)v*H2 + u];
            h2[u] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v*C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```