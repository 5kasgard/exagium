```hypothesis
Family: label-anofeat (anomaly-specific feature linear). The task injects spikes, level shifts, and frequency changes into 64-sample sinusoids. Hand-crafted features (mean, std, min, max of signal and its first/second differences; spike counts; zero-crossing rate) capture these anomalies with far fewer dimensions than per-byte one-hots, so a linear model on them should match or beat label-linear accuracy at much lower inference cost. If dev accuracy falls below 0.97 or instructions exceed 5000, the approach fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C31  # "FEL1"
FEATURE_FUNCS = [
    ("mean", lambda x: x.mean()),
    ("std",  lambda x: x.std()),
    ("min",  lambda x: x.min()),
    ("max",  lambda x: x.max()),
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32)
    # first difference (63)
    dx = x[:, 1:] - x[:, :-1]
    # second difference (62)
    ddx = dx[:, 1:] - dx[:, :-1]
    feats = []
    for name, fn in FEATURE_FUNCS:
        feats.append(fn(x).reshape(n, 1))
        feats.append(fn(dx).reshape(n, 1))
        feats.append(fn(ddx).reshape(n, 1))
    # spike counts: |x - mean| > 3*std
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    feats.append(((x - mu) > 3*sd).sum(axis=1, keepdims=True).astype(np.float32))
    feats.append(((mu - x) > 3*sd).sum(axis=1, keepdims=True).astype(np.float32))
    # zero-crossing rate of dx
    zc = ((dx[:, :-1] * dx[:, 1:]) < 0).sum(axis=1, keepdims=True).astype(np.float32)
    feats.append(zc)
    return np.hstack(feats)  # (n, F)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    Z = extract_features(X)          # (n, F)
    n, F = Z.shape

    # normalize features on training set
    fmu = Z.mean(axis=0).astype(np.float32)
    fsd = Z.std(axis=0).astype(np.float32)
    fsd[fsd == 0] = 1.0
    Zn = ((Z - fmu) / fsd).astype(np.float32)

    # linear model
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zn[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights: magic, F, C, fmu[F], fsd[F], W[F*C], b[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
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
    if (nw < 12 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    long expected = 12L + 4L * F * 2 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fmu = (const float *)(hd + 3);
    const float *fsd = fmu + F;
    const float *W   = fsd + F;
    const float *b   = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* compute features */
        float sum = 0, sum2 = 0;
        float minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v*v;
            if (v < minv) minv = v; if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean*mean);
        if (std < 1e-6f) std = 1e-6f;

        /* first differences */
        float dx[63];
        for (int j = 0; j < 63; j++) dx[j] = xi[j+1] - xi[j];
        float sum_dx = 0, sum2_dx = 0, min_dx = dx[0], max_dx = dx[0];
        for (int j = 0; j < 63; j++) {
            sum_dx += dx[j]; sum2_dx += dx[j]*dx[j];
            if (dx[j] < min_dx) min_dx = dx[j]; if (dx[j] > max_dx) max_dx = dx[j];
        }
        float mean_dx = sum_dx / 63.0f;
        float std_dx = sqrtf(sum2_dx / 63.0f - mean_dx*mean_dx);
        if (std_dx < 1e-6f) std_dx = 1e-6f;

        /* second differences */
        float ddx[62];
        for (int j = 0; j < 62; j++) ddx[j] = dx[j+1] - dx[j];
        float sum_ddx = 0, sum2_ddx = 0, min_ddx = ddx[0], max_ddx = ddx[0];
        for (int j = 0; j < 62; j++) {
            sum_ddx += ddx[j]; sum2_ddx += ddx[j]*ddx[j];
            if (ddx[j] < min_ddx) min_ddx = ddx[j]; if (ddx[j] > max_ddx) max_ddx = ddx[j];
        }
        float mean_ddx = sum_ddx / 62.0f;
        float std_ddx = sqrtf(sum2_ddx / 62.0f - mean_ddx*mean_ddx);
        if (std_ddx < 1e-6f) std_ddx = 1e-6f;

        /* spike counts */
        int spike_pos = 0, spike_neg = 0;
        for (int j = 0; j < 64; j++) {
            if (xi[j] - mean > 3*std) spike_pos++;
            if (mean - xi[j] > 3*std) spike_neg++;
        }
        /* zero-crossing rate of dx */
        int zc = 0;
        for (int j = 0; j < 62; j++) if (dx[j] * dx[j+1] < 0) zc++;

        /* pack features in same order as training */
        float raw[14] = {
            mean, std, minv, maxv,
            mean_dx, std_dx, min_dx, max_dx,
            mean_ddx, std_ddx, min_ddx, max_ddx,
            (float)spike_pos, (float)spike_neg,
            (float)zc
        };
        for (int f = 0; f < F; f++) feat[f] = (raw[f] - fmu[f]) / fsd[f];

        /* linear scores */
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < F; f++) {
            float v = feat[f];
            for (int c = 0; c < C; c++) score[c] += v * W[(long)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```