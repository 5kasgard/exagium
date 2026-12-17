```hypothesis
Family: label-temporal-mlp. A small MLP on 14 hand-crafted temporal features (mean, std, range, first/second diff stats, autocorrelations) extracted from the 64-sample window. The features directly target the three anomaly types (spike, level shift, frequency change). A 16-unit ReLU hidden layer adds non-linearity while keeping inference extremely fast (≈200 FLOPs/item). If dev accuracy does not exceed label-linear by ≥0.5 pp, the feature set is insufficient.
```
```python
"""label-temporal-mlp: temporal features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 14
MAGIC = 0x54454D50  # 'TEMP'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: (n, 64) uint8
    x = x.astype(np.float32)
    n = x.shape[0]
    feats = np.zeros((n, N_FEAT), np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: range
    feats[:, 2] = x.max(axis=1) - x.min(axis=1)
    # first differences (63)
    fd = x[:, 1:] - x[:, :-1]
    # 3: mean fd
    feats[:, 3] = fd.mean(axis=1)
    # 4: std fd
    feats[:, 4] = fd.std(axis=1)
    # 5: max abs fd
    feats[:, 5] = np.abs(fd).max(axis=1)
    # second differences (62)
    sd = fd[:, 1:] - fd[:, :-1]
    # 6: mean sd
    feats[:, 6] = sd.mean(axis=1)
    # 7: std sd
    feats[:, 7] = sd.std(axis=1)
    # 8: max abs sd
    feats[:, 8] = np.abs(sd).max(axis=1)
    # autocorrelations at lags 1,2,4,8,16
    xc = x - feats[:, 0:1]
    var = (xc * xc).sum(axis=1)  # 64 * var
    for idx, lag in enumerate([1, 2, 4, 8, 16]):
        if lag < 64:
            num = (xc[:, :64-lag] * xc[:, lag:]).sum(axis=1)
            ac = np.zeros(n, np.float32)
            nz = var != 0
            ac[nz] = num[nz] / var[nz]
            feats[:, 9 + idx] = ac
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = extract_features(X)
    # normalize features
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)
    n, k = Z.shape
    assert k == N_FEAT
    rng = np.random.default_rng(SEED)
    # init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            h = np.maximum(z @ W1 + b1, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (h > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights
    out = struct.pack("<4i", MAGIC, N_FEAT, H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-temporal-mlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 14 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (2 * n_feat + n_feat * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + n_feat;
    const float *W1 = f_std + n_feat;
    const float *b1 = W1 + (long)n_feat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* compute 14 features in float32 */
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        float std = var > 0 ? sqrtf(var) : 0.0f;
        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv - minv;
        /* first differences */
        float fd[63];
        float sum_fd = 0.0f, sum2_fd = 0.0f, max_abs_fd = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xi[j+1] - xi[j];
            fd[j] = d;
            sum_fd += d;
            sum2_fd += d * d;
            float ad = fabsf(d);
            if (ad > max_abs_fd) max_abs_fd = ad;
        }
        float mean_fd = sum_fd / 63.0f;
        float var_fd = sum2_fd / 63.0f - mean_fd * mean_fd;
        feat[3] = mean_fd;
        feat[4] = var_fd > 0 ? sqrtf(var_fd) : 0.0f;
        feat[5] = max_abs_fd;
        /* second differences */
        float sd[62];
        float sum_sd = 0.0f, sum2_sd = 0.0f, max_abs_sd = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = fd[j+1] - fd[j];
            sd[j] = d;
            sum_sd += d;
            sum2_sd += d * d;
            float ad = fabsf(d);
            if (ad > max_abs_sd) max_abs_sd = ad;
        }
        float mean_sd = sum_sd / 62.0f;
        float var_sd = sum2_sd / 62.0f - mean_sd * mean_sd;
        feat[6] = mean_sd;
        feat[7] = var_sd > 0 ? sqrtf(var_sd) : 0.0f;
        feat[8] = max_abs_sd;
        /* autocorrelations */
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xi[j] - mean;
        float var_x = var * 64.0f;
        int lags[5] = {1,2,4,8,16};
        for (int li = 0; li < 5; li++) {
            int lag = lags[li];
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += xc[j] * xc[j+lag];
            feat[9+li] = (var_x != 0) ? num / var_x : 0.0f;
        }
        /* normalize */
        for (int j = 0; j < n_feat; j++) {
            float s = f_std[j];
            feat[j] = (feat[j] - f_mean[j]) / (s != 0 ? s : 1.0f);
        }
        /* hidden layer */
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < n_feat; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0 ? acc : 0.0f;
        }
        /* output layer */
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            scores[c] = acc;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```