```hypothesis
Embedding MLP (label-emb-mlp): each of 14 byte features gets a 256×8 embedding table; concatenated embeddings (112-d) feed a 64-unit ReLU layer then 2-class output. Learns ordinal continuity and categorical similarity better than one-hot, with O(1) lookup inference. Expects >0.8664 dev accuracy at <5000 instructions/item; fails if ≤0.860 or ≥5000 ins/item.
```
```python
"""Embedding MLP for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Each of d byte features has a 256×E embedding table. Concatenated embeddings (d*E) -> ReLU(H) -> C classes.
Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)). Seed 1.
Exports: magic 0x454D424D, d, E, H, C; float32 emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

E, H = 8, 64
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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Embedding tables: (d, 256, E)
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # MLP weights
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    flat_shapes = [p.size for p in params]
    state_m = [np.zeros(s, np.float32) for s in flat_shapes]
    state_v = [np.zeros(s, np.float32) for s in flat_shapes]

    def pack_params(ps):
        return np.concatenate([p.ravel() for p in ps])

    def unpack_params(flat):
        out, idx = [], 0
        for sh, sz in zip(shapes, flat_shapes):
            out.append(flat[idx:idx + sz].reshape(sh))
            idx += sz
        return out

    def forward(Z_emb):
        # Z_emb: (batch, d*E)
        h = Z_emb @ W1 + b1
        h = np.maximum(h, 0)
        logits = h @ W2 + b2
        return h, logits

    def loss_grad(logits, yy):
        # logits: (batch, C), yy: (batch,)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)  # dL/dlogits

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yy = X[idx], y[idx]
            bsz = len(yy)

            # Embedding lookup
            Z_emb = np.empty((bsz, d * E), np.float32)
            for j in range(d):
                Z_emb[:, j * E:(j + 1) * E] = emb[j, xi[:, j]]

            # Forward
            h, logits = forward(Z_emb)
            g_logits = loss_grad(logits, yy)

            # Backward
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_h = (g_logits @ W2.T) * (h > 0)
            g_W1 = Z_emb.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            g_Z_emb = g_h @ W1.T  # (bsz, d*E)

            # Embedding gradients
            g_emb = np.zeros_like(emb)
            for j in range(d):
                vals = xi[:, j]
                g_slice = g_Z_emb[:, j * E:(j + 1) * E]
                np.add.at(g_emb[j], vals, g_slice)

            # Pack gradients
            grads_flat = pack_params([g_emb, g_W1, g_b1, g_W2, g_b2])

            # Adam update
            t += 1
            flat_params = pack_params(params)
            for i in range(len(state_m)):
                state_m[i] *= 0.9; state_m[i] += 0.1 * grads_flat[
                    sum(flat_shapes[:i]):sum(flat_shapes[:i + 1])
                ]
                state_v[i] *= 0.999; state_v[i] += 0.001 * grads_flat[
                    sum(flat_shapes[:i]):sum(flat_shapes[:i + 1])
                ] ** 2
                m_hat = state_m[i] / (1 - 0.9 ** t)
                v_hat = state_v[i] / (1 - 0.999 ** t)
                flat_params[
                    sum(flat_shapes[:i]):sum(flat_shapes[:i + 1])
                ] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            params = unpack_params(flat_params)
            emb, W1, b1, W2, b2 = params

    # Export
    magic = 0x454D424D  # 'EMBM'
    out = struct.pack("<5i", magic, d, E, H, C)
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
/* Embedding MLP for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0..255). Output: 1 byte class index.
 * Weights format: magic 0x454D424D, int32 d,E,H,C; float32 emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 14 || E != 8 || H != 64 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear layer 1: h = ReLU(emb_concat @ W1 + b1)
        for (int u = 0; u < H; u++) h[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int ee = 0; ee < E; ee++) {
                float ev = e[ee];
                const float *w1_col = W1 + ((long)j * E + ee) * H;
                for (int u = 0; u < H; u++) h[u] += ev * w1_col[u];
            }
        }
        for (int u = 0; u < H; u++) if (h[u] < 0.0f) h[u] = 0.0f;

        // Linear layer 2: logits = h @ W2 + b2
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            const float *w2_row = W2 + (long)u * C;
            for (int c = 0; c < C; c++) logits[c] += hu * w2_row[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```