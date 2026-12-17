```hypothesis
Family: label-cnn1d — per-position z-scored 1D CNN (16 filters, kernel 5, GAP, linear).
Why: Anomalies (spikes, level shifts, frequency changes) manifest as local temporal deviations
     that per-position linear models miss; a tiny CNN captures these with ~5k FLOPs/item.
Failure: If dev accuracy ≤ label-linear, temporal structure adds no exploitable signal beyond
         per-position statistics for this anomaly type.
```
```python
"""label-cnn1d: per-position z-scored 1D CNN (16 filters, kernel 5, GAP, linear) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: int32 magic 0x434E4E31, d, C, F, K; float32 mean[d], std[d]; float32 W[F][K], b[F]; float32 V[F][C], c[C]."""
import json, math, struct, sys

import numpy as np

F, K, SEED = 16, 5, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd)[:, None, :]  # (N, 1, d)

    # Initialize weights
    W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(F, np.float32)
    V = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    c = np.zeros(C, np.float32)

    params = [W, b, V, c]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]  # (B, 1, d)
            yy = y[idx]
            B = x.shape[0]

            # Forward conv with padding
            pad = K // 2
            xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode='constant')  # (B, 1, d+2*pad)
            h = np.zeros((B, F, d), np.float32)
            for f in range(F):
                for kk in range(K):
                    h[:, f, :] += xp[:, 0, kk:kk+d] * W[f, kk]
            h += b[None, :, None]
            h = np.maximum(h, 0)  # ReLU

            # Global average pool
            h_pool = h.mean(axis=2)  # (B, F)

            # FC logits
            logits = h_pool @ V + c  # (B, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            # Backprop
            grad_V = h_pool.T @ grad_logits + L2 * V
            grad_c = grad_logits.sum(axis=0)
            grad_h_pool = grad_logits @ V.T
            grad_h = grad_h_pool[:, :, None] * (h > 0)

            grad_W = np.zeros_like(W)
            for f in range(F):
                for kk in range(K):
                    grad_W[f, kk] = np.sum(grad_h[:, f, :] * xp[:, 0, kk:kk+d])
            grad_b = grad_h.sum(axis=(0, 2))
            grad_W += L2 * W

            grads = [grad_W, grad_b, grad_V, grad_c]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<5i", 0x434E4E31, d, C, F, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += c.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d: ./infer weights.bin in.rec N
 * Per-position z-scored 1D CNN (F filters, kernel K, GAP, linear). Input: d bytes. Output: 1 byte class. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C < 1 || C > 256 || F < 1 || K < 1 || K > d + 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)F * K;
    const float *V = b + F;
    const float *c = V + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *h = malloc(sizeof(float) * F * d);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mu[j]) / sd[j];
        }

        for (int f = 0; f < F; f++) {
            const float *wf = W + (long)f * K;
            float bf = b[f];
            for (int j = 0; j < d; j++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) acc += xn[idx] * wf[kk];
                }
                h[(long)f * d + j] = acc > 0.0f ? acc : 0.0f;
            }
        }

        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            const float *hf = h + (long)f * d;
            for (int j = 0; j < d; j++) sum += hf[j];
            pool[f] = sum / d;
        }

        for (int cls = 0; cls < C; cls++) {
            float acc = c[cls];
            for (int f = 0; f < F; f++) {
                acc += pool[f] * V[(long)f * C + cls];
            }
            logits[cls] = acc;
        }

        unsigned char best = 0;
        for (int cls = 1; cls < C; cls++) {
            if (logits[cls] > logits[best]) best = (unsigned char)cls;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```