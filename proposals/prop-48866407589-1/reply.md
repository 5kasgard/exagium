```hypothesis
The label-embmlp family learns position-specific 64-dim dense embeddings for each of the 16 context bytes, projects each through a position-specific linear map to a 256-unit shared hidden layer (ReLU), then a linear output to 65 classes. The factorized first layer (emb[j] @ W1_blocks[j]) generalizes across similar characters while retaining position sensitivity, capturing n-gram statistics continuously. Precomputed per-position tables make inference fast. It should beat Kneser-Ney (0.5157) by modeling longer-range interactions. Failure: dev accuracy ≤ 0.51.
```
```python
import json, math, struct, sys

import numpy as np

E = 64
H = 256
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

    n = X.shape[0]
    n_tune = n // 5
    X_train, y_train = X[:-n_tune], y[:-n_tune]

    rng = np.random.default_rng(SEED)

    emb = [(rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32) for _ in range(d)]
    W1_blocks = [(rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32) for _ in range(d)]
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = emb + W1_blocks + [b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        batch_size = X_batch.shape[0]
        h = np.zeros((batch_size, H), np.float32)
        for j in range(d):
            h += emb[j][X_batch[:, j]] @ W1_blocks[j]
        h += b1
        h = np.maximum(h, 0)
        logits = h @ W2 + b2
        return logits, h

    def loss_grad(logits, y_batch, h):
        batch_size = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch_size), y_batch] -= 1.0
        probs /= batch_size

        g_W2 = h.T @ probs
        g_b2 = probs.sum(0)

        g_h = probs @ W2.T
        g_h_pre = g_h * (h > 0)

        g_b1 = g_h_pre.sum(0)

        g_emb = [np.zeros_like(e) for e in emb]
        g_W1_blocks = [np.zeros_like(w) for w in W1_blocks]
        for j in range(d):
            x_j = X_batch[:, j]
            g_W1_blocks[j] = emb[j][x_j].T @ g_h_pre
            np.add.at(g_emb[j], x_j, g_h_pre @ W1_blocks[j].T)

        return g_emb, g_W1_blocks, g_b1, g_W2, g_b2

    t = 0
    n_train = X_train.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))

    for _ in range(max_epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            X_batch, y_batch = X_train[idx], y_train[idx]

            logits, h = forward(X_batch)
            g_emb, g_W1_blocks, g_b1, g_W2, g_b2 = loss_grad(logits, y_batch, h)

            for j in range(d):
                g_emb[j] += L2 * emb[j]
                g_W1_blocks[j] += L2 * W1_blocks[j]
            g_b1 += L2 * b1
            g_W2 += L2 * W2
            g_b2 += L2 * b2

            t += 1
            grads = g_emb + g_W1_blocks + [g_b1, g_W2, g_b2]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    T = np.stack([emb[j] @ W1_blocks[j] for j in range(d)], axis=0).astype(np.float32)

    magic = 0x454D4231
    out = struct.pack("<5i", magic, d, H, C, E)
    out += T.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], E = hd[4];
    if (C < 1 || C > 256 || d != 16 || E != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0) acc[h] = 0;
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            if (ah != 0) {
                const float *w2 = W2 + (long)h * C;
                for (int c = 0; c < C; c++) s[c] += ah * w2[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```