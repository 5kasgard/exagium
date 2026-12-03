```hypothesis
A small Elman RNN with byte embeddings processes the 16-byte context sequentially, capturing local
sequential dependencies that n-grams miss while staying tiny. With embedding dim 32 and hidden size
64 it has ~12k parameters, trains in seconds, and runs in a few microseconds per item. If dev
accuracy does not exceed 0.5157 (Kneser-Ney) the sequential inductive bias is insufficient for this
task.
```

```python
"""Elman RNN for next-byte prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Embedding 256xE, hidden H, tanh, Adam.
Exports: magic 0x524E4E01, d, E, H, C; float32 emb[256][E], Wxh[E][H], Whh[H][H], bh[H], Why[H][C], by[C]."""
import json, math, struct, sys

import numpy as np

E, H, SEED = 32, 64, 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-5, 64, 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Xavier init
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    Wxh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    Whh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    bh = np.zeros(H, np.float32)
    Why = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    by = np.zeros(C, np.float32)

    params = [emb, Wxh, Whh, bh, Why, by]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            h = np.zeros((bsz, H), np.float32)
            hs = np.zeros((bsz, d, H), np.float32)
            for step in range(d):
                e = emb[xb[:, step]]
                h = np.tanh(e @ Wxh + h @ Whh + bh)
                hs[:, step] = h
            logits = h @ Why + by
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz

            # backward
            dWhy = h.T @ probs
            dby = probs.sum(0)
            dh = probs @ Why.T

            dWxh = np.zeros_like(Wxh)
            dWhh = np.zeros_like(Whh)
            dbh = np.zeros_like(bh)
            demb = np.zeros_like(emb)

            for step in reversed(range(d)):
                dtanh = dh * (1 - hs[:, step] ** 2)
                e = emb[xb[:, step]]
                dWxh += e.T @ dtanh
                dWhh += (hs[:, step - 1] if step else np.zeros((bsz, H))).T @ dtanh
                dbh += dtanh.sum(0)
                demb[xb[:, step]] += dtanh @ Wxh.T
                dh = dtanh @ Whh.T

            # L2
            for p, dp in zip(params, [demb, dWxh, dWhh, dbh, dWhy, dby]):
                dp += L2 * p

            # Adam update
            t += 1
            for i, (p, dp) in enumerate(zip(params, [demb, dWxh, dWhh, dbh, dWhy, dby])):
                m[i] = 0.9 * m[i] + 0.1 * dp
                v[i] = 0.999 * v[i] + 0.001 * dp * dp
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<5i", 0x524E4E01, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += Wxh.astype("<f4").tobytes()
    out += Whh.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += Why.astype("<f4").tobytes()
    out += by.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Elman RNN inference: ./infer weights.bin in.rec N
 * Input record: d bytes (context). Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expect = 20L + 4L * ((long)256 * E + (long)E * H + (long)H * H + H + (long)H * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *Wxh = emb + 256L * E;
    const float *Whh = Wxh + (long)E * H;
    const float *bh  = Whh + (long)H * H;
    const float *Why = bh  + H;
    const float *by  = Why + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + (long)xi[step] * E;
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * Wxh[(long)k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Whh[(long)k2 * H + j];
                tmp[j] = tanhf(sum);
            }
            memcpy(h, tmp, H * sizeof(float));
        }
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Why[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```