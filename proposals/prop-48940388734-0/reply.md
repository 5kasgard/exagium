```hypothesis
Factorization Machine (degree-2) with k=4 latent factors per class. Captures pairwise pixel interactions (strokes, curves) in 8x8 digits efficiently: O(d*k*C) = 64*4*10 = 2560 FLOPs/item, near-linear speed. Uses same ordinal z-scoring as label-linear but adds interaction term 0.5*sum_f[(sum_i V_ifc*x_i)^2 - sum_i(V_ifc*x_i)^2]. Trained with deterministic Adam on cross-entropy. Should beat label-linear (96.1%) approaching MLP (97.7%) at ~2x linear cost. Failure: if interactions don't help digits or optimization underfits.
```
```python
"""Factorization Machine (degree-2) for label tasks with fixed-size ordinal bytes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports: magic 0x464D3231, d, k, C; float32 mean[d], std[d], w0[C], w[C][d], V[C][d][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 128, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # Z-score each ordinal feature (all are ordinal per card)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)  # (n, d)

    n = Z.shape[0]
    # Parameters per class: w0 (1), w (d), V (d, K)
    w0 = np.zeros(C, np.float32)
    w = (rng.uniform(-0.01, 0.01, (C, d)) * math.sqrt(2.0 / d)).astype(np.float32)
    V = (rng.uniform(-0.01, 0.01, (C, d, K)) * math.sqrt(2.0 / d)).astype(np.float32)

    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def scores(Zb):
        # Zb: (b, d) -> (b, C)
        lin = Zb @ w.T + w0  # (b, C)
        inter = np.zeros((Zb.shape[0], C), np.float32)
        for c in range(C):
            Vc = V[c]  # (d, K)
            Vx = Zb @ Vc  # (b, K)
            Vx2 = (Zb**2) @ (Vc**2)  # (b, K)
            inter[:, c] = 0.5 * np.sum(Vx**2 - Vx2, axis=1)
        return lin + inter

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Zb, yy = Z[idx], y[idx]
            S = scores(Zb)
            G = softmax_grad(S, yy)  # (b, C)

            # Gradients
            gw0 = G.sum(axis=0) + L2 * w0
            gw = G.T @ Zb + L2 * w
            gV = np.zeros_like(V)
            for c in range(C):
                gc = G[:, c:c+1]  # (b, 1)
                Vc = V[c]  # (d, K)
                Vx = Zb @ Vc  # (b, K)
                # d/dV = sum_b gc_b * (Vx_b * Zb_b^T - (Vc * Zb_b^2)^T)
                # = Zb^T @ (gc * Vx) - (gc * Zb^2)^T @ Vc
                gV[c] = Zb.T @ (gc * Vx) - (gc * Zb**2).T @ Vc
                gV[c] += L2 * Vc

            grads = [gw0, gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C; mean[d], std[d], w0[C], w[C*d], V[C*d*K]
    out = struct.pack("<4i", 0x464D3231, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree-2) inference: ./infer weights.bin in.rec N
 * Each input record is d bytes (ordinal 0..16). Output: one byte class index.
 * Weights format: magic(0x464D3231), d, K, C; float32 mean[d], std[d], w0[C], w[C][d], V[C][d][K]. */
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
    float *hd = (float *)slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)hd;
    if (nw < 16 || hdr[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], K = hdr[2], C = hdr[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2*d + C + (long)C*d + (long)C*d*K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = hdr + 4;
    const float *std  = mean + d;
    const float *w0   = std + d;
    const float *w    = w0 + C;
    const float *V    = w + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    float *Vx = malloc(sizeof(float) * K);
    float *Vx2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        for (int c = 0; c < C; c++) {
            float s = w0[c];
            const float *wc = w + (long)c * d;
            for (int j = 0; j < d; j++) s += wc[j] * z[j];
            scores[c] = s;
        }

        for (int c = 0; c < C; c++) {
            const float *Vc = V + (long)c * d * K;
            memset(Vx, 0, sizeof(float) * K);
            memset(Vx2, 0, sizeof(float) * K);
            for (int j = 0; j < d; j++) {
                float zj = z[j];
                if (zj == 0.0f) continue;
                float zj2 = zj * zj;
                for (int f = 0; f < K; f++) {
                    float v = Vc[(long)j * K + f];
                    Vx[f] += v * zj;
                    Vx2[f] += v * v * zj2;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float t = Vx[f];
                inter += 0.5f * (t * t - Vx2[f]);
            }
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```