```hypothesis
Factorization Machine (label-fm) with embedding dim 8 captures pairwise feature interactions via the FM trick (O(d·k) not O(d²·k)), ideal for Adult's 14 mixed ordinal/categorical fields. Expected ~0.87 dev accuracy at ~500 Ir/item (vs GBDT 0.8664 at 7570). If dev accuracy ≤ 0.860 or Ir/item > 2000, the low-rank interaction assumption fails for this task.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread. Learns per-class linear weights and k-dim embeddings per field-value.
Forward uses FM trick: inter = 0.5*sum_k((sum_j v_jk)^2 - sum_j v_jk^2). Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(50, ceil(200000/n)).
Exports: int32 magic 0x464D3130, d, k, C; float32 w[C][d][256], V[C][d][256][k] (all little-endian)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 200000, 50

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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    w = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)
    mw, mV = np.zeros_like(w), np.zeros_like(V)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)
            logits = np.zeros((bsz, C), np.float32)
            dw = np.zeros_like(w)
            dV = np.zeros_like(V)
            for c in range(C):
                lin = w[c][np.arange(d), xb.T].sum(axis=0)
                V_gather = V[c, np.arange(d), xb.T]
                s = V_gather.sum(axis=0)
                s2 = (V_gather ** 2).sum(axis=0)
                inter = 0.5 * ((s ** 2 - s2).sum(axis=1))
                logits[:, c] = lin + inter
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz
            for c in range(C):
                g = probs[:, c]
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(dw[c, j], vals, g)
                    unique_vals = np.unique(vals)
                    V_j = V[c, j]
                    for v in unique_vals:
                        mask = (vals == v)
                        if not mask.any():
                            continue
                        g_masked = g[mask]
                        s_masked = s[mask]
                        diff = s_masked - V_j[v]
                        grad = (g_masked[:, None] * diff).sum(axis=0)
                        dV[c, j, v] += grad
            t += 1
            beta1, beta2 = 0.9, 0.999
            for param, grad, m, v in [(w, dw, mw, vw), (V, dV, mV, vV)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                param *= (1 - LR * L2)
    MAGIC = 0x464D3130
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per field). Output: 1 byte class index (argmax over C classes).
 * Weights format: int32 magic(0x464D3130), d, k, C; float32 w[C][d][256], V[C][d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || k < 1 || k > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)C * d * 256 + (long)C * d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *w = (const float *)(hd + 4);
    const float *V = w + (long)C * d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = (float *)malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int c = 0; c < C; c++) {
            float linear = 0.0f;
            float s[64] = {0}, s2[64] = {0};
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                const float *w_ptr = w + ((long)c * d * 256 + j * 256 + v);
                linear += *w_ptr;
                const float *V_ptr = V + ((long)c * d * 256 * k + j * 256 * k + v * k);
                for (int kk = 0; kk < k; kk++) {
                    float val = V_ptr[kk];
                    s[kk] += val;
                    s2[kk] += val * val;
                }
            }
            float inter = 0.0f;
            for (int kk = 0; kk < k; kk++) {
                inter += 0.5f * (s[kk] * s[kk] - s2[kk]);
            }
            scores[c] = linear + inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```