```hypothesis
Family: patchproto (patch prototype matching + logistic regression).
Why: Anomalies are local temporal patterns (spikes, steps, frequency changes) that 5-sample prototypes capture better than per-position linear weights. Cost is low: 8 prototypes × 5 taps × 60 positions ≈ 2400 multiply-adds per window.
Failure signal: dev accuracy ≤ 0.9695 (label-linear) or instructions > 51793.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 42
PATCH_SIZE = 5
N_PROTO = 8
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
KM_ITERS = 10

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

    # Per-position z-scoring
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)

    # Extract all patches (stride 1)
    n = Z.shape[0]
    patches = np.lib.stride_tricks.sliding_window_view(Z, PATCH_SIZE, axis=1).reshape(-1, PATCH_SIZE)

    # K-means prototypes (deterministic)
    idx = rng.choice(len(patches), N_PROTO, replace=False)
    proto = patches[idx].copy()
    for _ in range(KM_ITERS):
        diff = patches[:, None, :] - proto[None, :, :]
        dists = (diff * diff).sum(axis=2)
        assign = dists.argmin(axis=1)
        for k in range(N_PROTO):
            m = assign == k
            if m.any():
                proto[k] = patches[m].mean(axis=0)

    # Feature extraction: min distance to each prototype + global mean/std
    F = N_PROTO + 2
    feats = np.zeros((n, F), np.float32)
    for i in range(n):
        wp = np.lib.stride_tricks.sliding_window_view(Z[i], PATCH_SIZE)
        diff = wp[:, None, :] - proto[None, :, :]
        dists = (diff * diff).sum(axis=2)
        feats[i, :N_PROTO] = dists.min(axis=0)
        feats[i, N_PROTO] = Z[i].mean()
        feats[i, N_PROTO + 1] = Z[i].std()

    # Logistic regression on features (Adam)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = feats[idx], y[idx]
            logits = xb @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            g = (probs / len(yb)).astype(np.float32)
            grads = [xb.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, P, K, F, C; mu[d], sd[d], proto[K][P], W[F][C], b[C]
    magic = 0x50505231  # 'PPR1'
    header = struct.pack("<6i", magic, d, PATCH_SIZE, N_PROTO, F, C)
    body = mu.tobytes() + sd.tobytes() + proto.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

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
    if (nw < 24 || hd[0] != 0x50505231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], P = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || P != 5 || K != 8 || F != 10 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L * (2L * d + (long)K * P + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 6);
    const float *sd = mu + d;
    const float *proto = sd + d;
    const float *W = proto + (long)K * P;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], wp[60][5];
    float min_dist[8], feats[10], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];

        for (int p = 0; p < 60; p++)
            for (int q = 0; q < 5; q++)
                wp[p][q] = z[p + q];

        for (int kk = 0; kk < K; kk++) min_dist[kk] = 1e30f;
        for (int p = 0; p < 60; p++) {
            for (int kk = 0; kk < K; kk++) {
                float dist = 0.0f;
                for (int q = 0; q < 5; q++) {
                    float diff = wp[p][q] - proto[(long)kk * P + q];
                    dist += diff * diff;
                }
                if (dist < min_dist[kk]) min_dist[kk] = dist;
            }
        }

        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < d; j++) { sum += z[j]; sum2 += z[j] * z[j]; }
        float mean = sum / d;
        float var = sum2 / d - mean * mean;
        float std = var > 0 ? sqrtf(var) : 0.0f;

        for (int kk = 0; kk < K; kk++) feats[kk] = min_dist[kk];
        feats[K] = mean;
        feats[K + 1] = std;

        for (int c = 0; c < C; c++) {
            float acc = b[c];
            for (int f = 0; f < F; f++) acc += feats[f] * W[(long)f * C + c];
            logits[c] = acc;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```