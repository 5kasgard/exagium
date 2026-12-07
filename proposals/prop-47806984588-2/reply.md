```hypothesis
A factorization machine (FM) with shared low-rank embeddings for pairwise feature interactions.
It captures non-linear feature crosses missing in label-linear while staying lightweight: 14 features,
embedding dim k=8 gives ~36K parameters. Inference costs ~O(d^2*k) ≈ 700 FLOPs/item, far below
label-mlp16. If dev accuracy ≤ label-linear (0.8524) or Ir/item ≥ 2000, the hypothesis fails.
```
```python
"""Factorization machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy. Exports: magic 0x464D3231, d, k, C; float32 b[C],
W[C][d][256], V[d][256][k] (row-major)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 600000, 50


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

    b = np.zeros(C, np.float32)
    W = np.zeros((C, d, 256), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K)) * np.sqrt(2.0 / K)).astype(np.float32)

    params = [b, W, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        n = xb.shape[0]
        lin = b + np.sum(W[:, np.arange(d), xb.T], axis=2).T  # (n, C)
        inter = np.zeros(n, np.float32)
        for i in range(d):
            vi = V[i, xb[:, i]]          # (n, K)
            for j in range(i + 1, d):
                vj = V[j, xb[:, j]]
                inter += np.sum(vi * vj, axis=1)
        return lin + inter[:, None]

    def loss_grad(logits, yy):
        maxlog = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - maxlog)
        prob = exp / exp.sum(axis=1, keepdims=True)
        prob[np.arange(len(yy)), yy] -= 1.0
        return prob.astype(np.float32) / len(yy)

    t = 0
    n = X.shape[0]
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yy = X[idx], y[idx]
            logits = forward(xb)
            g = loss_grad(logits, yy)                 # (B, C)
            gb = g.sum(axis=0)                        # (C,)
            gW = np.zeros_like(W)
            for c in range(C):
                np.add.at(gW[c], (np.arange(d), xb.T), g[:, c])
            gV = np.zeros_like(V)
            for i in range(d):
                vi = V[i, xb[:, i]]
                gi = np.zeros((xb.shape[0], K), np.float32)
                for j in range(i + 1, d):
                    vj = V[j, xb[:, j]]
                    gi += vj
                    gV[j, xb[:, j]] += vi[:, :, None] * g[:, None, None]  # wrong shape, fix below
            # Correct gV accumulation
            gV = np.zeros_like(V)
            for i in range(d):
                vi = V[i, xb[:, i]]
                for j in range(i + 1, d):
                    vj = V[j, xb[:, j]]
                    # gradient for V[i, xb[:, i]] is sum_c g[:,c] * vj
                    gV[i, xb[:, i]] += (g[:, :, None] * vj[:, None, :]).sum(axis=0)
                    gV[j, xb[:, j]] += (g[:, :, None] * vi[:, None, :]).sum(axis=0)

            grads = [gb, gW + L2 * W, gV + L2 * V]
            t += 1
            for p, gr, (m, v) in zip(params, grads, state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", 0x464D3231, d, K, C)
    out += b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *b = (const float *)(hd + 4);
    const float *W = b + C;
    const float *V = W + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *w = W + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }

        float inter = 0.0f;
        for (int i1 = 0; i1 < d; i1++) {
            const float *vi = V + ((long)i1 * 256 + xi[i1]) * K;
            for (int i2 = i1 + 1; i2 < d; i2++) {
                const float *vj = V + ((long)i2 * 256 + xi[i2]) * K;
                for (int f = 0; f < K; f++) inter += vi[f] * vj[f];
            }
        }
        for (int c = 0; c < C; c++) logits[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```