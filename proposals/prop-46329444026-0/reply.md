```hypothesis
Family: label-fm (Factorization Machine with per-byte-value embeddings, K=8).
Why: Adult income has strong pairwise interactions (education×occupation, marital-status×relationship) that linear models miss. FM captures all pairwise interactions via low-rank embeddings with O(d·K) inference (d=14, K=8), adding only ~200 FLOPs/item over linear. Deterministic Adam training, tiny weights (~129 KB).
Failure: Dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear.
```

```python
import json, math, struct, sys
import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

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
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            scores = np.full(B, w0, dtype=np.float32)
            sum_V = np.zeros((B, K), dtype=np.float32)
            sum_V_sq = np.zeros((B, K), dtype=np.float32)

            for j in range(d):
                v_idx = xb[:, j]
                scores += w[j, v_idx]
                V_j = V[j, v_idx]
                sum_V += V_j
                sum_V_sq += V_j * V_j

            interaction = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)
            scores += interaction

            p = 1.0 / (1.0 + np.exp(-scores))
            g = p - yb

            grad_w0 = np.mean(g)
            grad_w = np.zeros_like(w)
            grad_V = np.zeros_like(V)

            for j in range(d):
                v_idx = xb[:, j]
                np.add.at(grad_w[j], v_idx, g)
                V_j = V[j, v_idx]
                diff = sum_V - V_j
                for f in range(K):
                    np.add.at(grad_V[j, :, f], v_idx, g * diff[:, f])

            grad_w /= B
            grad_V /= B
            grad_w += L2 * w
            grad_V += L2 * V

            t += 1
            m_w0 = BETA1 * m_w0 + (1 - BETA1) * grad_w0
            v_w0 = BETA2 * v_w0 + (1 - BETA2) * grad_w0 * grad_w0
            w0 -= LR * (m_w0 / (1 - BETA1**t)) / (np.sqrt(v_w0 / (1 - BETA2**t)) + EPS)

            m_w = BETA1 * m_w + (1 - BETA1) * grad_w
            v_w = BETA2 * v_w + (1 - BETA2) * grad_w * grad_w
            w -= LR * (m_w / (1 - BETA1**t)) / (np.sqrt(v_w / (1 - BETA2**t)) + EPS)

            m_V = BETA1 * m_V + (1 - BETA1) * grad_V
            v_V = BETA2 * v_V + (1 - BETA2) * grad_V * grad_V
            V -= LR * (m_V / (1 - BETA1**t)) / (np.sqrt(v_V / (1 - BETA2**t)) + EPS)

    header = struct.pack("<4i", 0x464D3100, d, K, C)
    out = header + np.array([w0], dtype=np.float32).tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * K * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    float w0 = ptr[0];
    const float *w = ptr + 1;
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_V[16], sum_V_sq[16];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = w0;
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += w[(long)j * 256 + v];
            const float *V_jv = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = V_jv[f];
                sum_V[f] += val;
                sum_V_sq[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++)
            score += 0.5f * (sum_V[f] * sum_V[f] - sum_V_sq[f]);
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```