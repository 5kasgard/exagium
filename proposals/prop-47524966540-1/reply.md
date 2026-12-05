```hypothesis
A small GRU with shared byte embeddings captures sequential dependencies better than fixed-order n-grams. With 32-d embeddings and 32 hidden units it has ~16k parameters, inference cost similar to label-gbdt, and should exceed label-kn's 0.5157 accuracy. If dev accuracy < 0.50 the recurrence adds no value over n-grams.
```

```python
"""GRU family for next-byte prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Embedding 32, GRU 32, Adam lr=1e-3, batch 64, epochs 20."""
import json, math, struct, sys

import numpy as np

EMB_DIM, HIDDEN, SEED = 32, 32, 1
LR, BATCH, EPOCHS, CLIP = 1e-3, 64, 20, 1.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.uniform(-1, 1, (256, EMB_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # GRU: combined W [3*H, EMB_DIM+H], b [3*H]
    W_gru = (rng.uniform(-1, 1, (3 * HIDDEN, EMB_DIM + HIDDEN)) * math.sqrt(6.0 / (EMB_DIM + HIDDEN))).astype(np.float32)
    b_gru = np.zeros(3 * HIDDEN, np.float32)
    W_out = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_gru, b_gru, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            h = np.zeros((B, HIDDEN), np.float32)
            # store for backward
            xs = []          # embeddings (B, d, EMB_DIM)
            hs = [h.copy()]  # h at each step (d+1, B, HIDDEN)
            gates = []       # (B, d, 3*HIDDEN)
            for j in range(d):
                x_emb = emb[xb[:, j]]               # (B, EMB_DIM)
                xs.append(x_emb)
                concat = np.concatenate([x_emb, h], axis=1)   # (B, EMB_DIM+HIDDEN)
                g = concat @ W_gru.T + b_gru        # (B, 3*HIDDEN)
                gates.append(g)
                z = sigmoid(g[:, :HIDDEN])
                r = sigmoid(g[:, HIDDEN:2*HIDDEN])
                h_tilde = np.tanh(g[:, 2*HIDDEN:])
                h = (1 - z) * h + z * h_tilde
                hs.append(h.copy())

            # output
            logits = h @ W_out.T + b_out            # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs_y = probs[np.arange(B), yb]
            loss = -np.log(probs_y + 1e-12).mean()

            # backward
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dW_out = h.T @ dlogits
            db_out = dlogits.sum(axis=0)

            dh_next = dlogits @ W_out
            dW_gru = np.zeros_like(W_gru)
            db_gru = np.zeros_like(b_gru)
            demb = np.zeros_like(emb)

            for j in reversed(range(d)):
                g = gates[j]
                h_prev = hs[j]
                h_cur = hs[j + 1]
                x_emb = xs[j]

                z = sigmoid(g[:, :HIDDEN])
                r = sigmoid(g[:, HIDDEN:2*HIDDEN])
                h_tilde = np.tanh(g[:, 2*HIDDEN:])

                dh = dh_next
                dz = dh * (h_tilde - h_prev) * z * (1 - z)
                dr = dh * z * (1 - h_tilde**2) * (h_prev * r * (1 - r))
                dh_tilde = dh * z * (1 - h_tilde**2)

                dg = np.concatenate([dz, dr, dh_tilde], axis=1)   # (B, 3*HIDDEN)

                concat = np.concatenate([x_emb, h_prev], axis=1)
                dW_gru += dg.T @ concat
                db_gru += dg.sum(axis=0)

                dconcat = dg @ W_gru
                demb[xb[:, j]] += dconcat[:, :EMB_DIM]
                dh_next = dconcat[:, EMB_DIM:]

            # Adam update
            grads = [demb, dW_gru, db_gru, dW_out, db_out]
            # clip
            norm = math.sqrt(sum((g**2).sum() for g in grads))
            if norm > CLIP:
                scale = CLIP / norm
                grads = [g * scale for g in grads]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights: magic, d, EMB_DIM, HIDDEN, C, then arrays
    magic = 0x47525531  # "GRU1"
    out = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN, C)
    out += emb.astype("<f4").tobytes()
    out += W_gru.astype("<f4").tobytes()
    out += b_gru.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* GRU family for next-byte prediction: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], EMB_DIM = hd[2], HIDDEN = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20L
        + 4L * 256 * EMB_DIM
        + 4L * 3 * HIDDEN * (EMB_DIM + HIDDEN)
        + 4L * 3 * HIDDEN
        + 4L * HIDDEN * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * EMB_DIM;
    const float *W_gru = p; p += 3 * HIDDEN * (EMB_DIM + HIDDEN);
    const float *b_gru = p; p += 3 * HIDDEN;
    const float *W_out = p; p += HIDDEN * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(HIDDEN, sizeof(float));
    float *concat = malloc((EMB_DIM + HIDDEN) * sizeof(float));
    float *g = malloc(3 * HIDDEN * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, HIDDEN * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * EMB_DIM;
            memcpy(concat, e, EMB_DIM * sizeof(float));
            memcpy(concat + EMB_DIM, h, HIDDEN * sizeof(float));
            for (int row = 0; row < 3 * HIDDEN; row++) {
                float sum = b_gru[row];
                const float *w = W_gru + row * (EMB_DIM + HIDDEN);
                for (int col = 0; col < EMB_DIM + HIDDEN; col++) sum += concat[col] * w[col];
                g[row] = sum;
            }
            for (int u = 0; u < HIDDEN; u++) {
                float z = sigmoidf(g[u]);
                float r = sigmoidf(g[HIDDEN + u]);
                float h_tilde = tanhf(g[2 * HIDDEN + u]);
                h[u] = (1.0f - z) * h[u] + z * h_tilde;
            }
        }
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int u = 0; u < HIDDEN; u++) sum += h[u] * W_out[u * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```