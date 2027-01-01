```hypothesis
Family: label-tfeat (temporal feature logistic regression).
Why: Anomalies (spikes, level shifts, frequency changes) are temporal patterns poorly captured by per-position linear models. Hand-crafted features (differences, window stats, autocorrelation) explicitly encode these patterns. A linear model on 204 standardized features should match/exceed 0.988 accuracy at ~2k instructions/item (feature compute + dot product).
Failure signal: Dev accuracy ≤ 0.97 or instructions/item > 5000.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):
    n = X.shape[0]
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = (X.astype(np.float32) - mu) / sd
    feats = []
    feats.append(Z)
    diff1 = Z[:, 1:] - Z[:, :-1]
    feats.append(diff1)
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats.append(diff2)
    win_means = []
    for w in range(4):
        win_means.append(Z[:, w*16:(w+1)*16].mean(axis=1, keepdims=True))
    feats.append(np.concatenate(win_means, axis=1))
    win_stds = []
    for w in range(4):
        win_stds.append(Z[:, w*16:(w+1)*16].std(axis=1, keepdims=True))
    feats.append(np.concatenate(win_stds, axis=1))
    zc = ((Z[:, :-1] * Z[:, 1:]) < 0).sum(axis=1, keepdims=True).astype(np.float32)
    feats.append(zc)
    max_abs = np.abs(Z).max(axis=1, keepdims=True)
    feats.append(max_abs)
    sum_abs_diff = np.abs(diff1).sum(axis=1, keepdims=True)
    feats.append(sum_abs_diff)
    acs = []
    z_norm_sq = (Z * Z).sum(axis=1, keepdims=True) + 1e-8
    for lag in [1, 2, 4, 8]:
        if lag < 64:
            ac = (Z[:, :-lag] * Z[:, lag:]).sum(axis=1, keepdims=True) / z_norm_sq
        else:
            ac = np.zeros((n, 1), dtype=np.float32)
        acs.append(ac)
    feats.append(np.concatenate(acs, axis=1))
    F = np.concatenate(feats, axis=1).astype(np.float32)
    return F, mu, sd

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64
    rng = np.random.default_rng(SEED)
    F, pos_mu, pos_sd = compute_features(X)
    n, nf = F.shape
    feat_mu = F.mean(axis=0).astype(np.float32)
    feat_sd = F.std(axis=0).astype(np.float32)
    feat_sd[feat_sd == 0] = 1.0
    Zf = (F - feat_mu) / feat_sd
    W = (rng.uniform(-1, 1, (nf, C)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zf[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    magic = 0x54464554
    out = struct.pack("<4i", magic, nf, C, 64)
    out += pos_mu.astype("<f4").tobytes()
    out += pos_sd.astype("<f4").tobytes()
    out += feat_mu.astype("<f4").tobytes()
    out += feat_sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x54464554) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nf = hd[1], C = hd[2], d = hd[3];
    if (C != 2 || d != 64 || nf != 204) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + 64*4*2 + (long)nf*4*2 + (long)nf*C*4 + C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *pos_mu = (const float *)(hd + 4);
    const float *pos_sd = pos_mu + 64;
    const float *feat_mu = pos_sd + 64;
    const float *feat_sd = feat_mu + nf;
    const float *W = feat_sd + nf;
    const float *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(64 * sizeof(float));
    float *diff1 = malloc(63 * sizeof(float));
    float *diff2 = malloc(62 * sizeof(float));
    float *feats = malloc(nf * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < 64; j++) z[j] = (xi[j] - pos_mu[j]) / pos_sd[j];
        for (int j = 0; j < 63; j++) diff1[j] = z[j+1] - z[j];
        for (int j = 0; j < 62; j++) diff2[j] = diff1[j+1] - diff1[j];
        int fi = 0;
        for (int j = 0; j < 64; j++) feats[fi++] = z[j];
        for (int j = 0; j < 63; j++) feats[fi++] = diff1[j];
        for (int j = 0; j < 62; j++) feats[fi++] = diff2[j];
        for (int w = 0; w < 4; w++) {
            float sum = 0.0f;
            for (int j = 0; j < 16; j++) sum += z[w*16 + j];
            feats[fi++] = sum / 16.0f;
        }
        for (int w = 0; w < 4; w++) {
            float mean = feats[64 + 63 + 62 + w];
            float var = 0.0f;
            for (int j = 0; j < 16; j++) { float d = z[w*16 + j] - mean; var += d * d; }
            feats[fi++] = sqrtf(var / 16.0f);
        }
        int zc = 0;
        for (int j = 0; j < 63; j++) if (z[j] * z[j+1] < 0.0f) zc++;
        feats[fi++] = (float)zc;
        float max_abs = 0.0f;
        for (int j = 0; j < 64; j++) { float a = fabsf(z[j]); if (a > max_abs) max_abs = a; }
        feats[fi++] = max_abs;
        float sad = 0.0f;
        for (int j = 0; j < 63; j++) sad += fabsf(diff1[j]);
        feats[fi++] = sad;
        float z_norm_sq = 0.0f;
        for (int j = 0; j < 64; j++) z_norm_sq += z[j] * z[j];
        z_norm_sq += 1e-8f;
        int lags[4] = {1, 2, 4, 8};
        for (int li = 0; li < 4; li++) {
            int lag = lags[li];
            float ac = 0.0f;
            for (int j = 0; j < 64 - lag; j++) ac += z[j] * z[j+lag];
            feats[fi++] = ac / z_norm_sq;
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < nf; f++) {
            float val = (feats[f] - feat_mu[f]) / feat_sd[f];
            for (int c = 0; c < C; c++) scores[c] += val * W[(long)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(z); free(diff1); free(diff2); free(feats); free(scores);
    return 0;
}
```