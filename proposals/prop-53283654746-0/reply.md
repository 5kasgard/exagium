```hypothesis
Family "anomfeat": hand-crafted time-series features (statistics, differences, autocorrelations, moments) fed to a small ReLU MLP. The three anomaly types (spike, level shift, frequency change) produce distinct signatures in 1st/2nd differences and autocorrelation that raw bytes obscure. A 21-feature vector + 16-hidden-unit MLP should surpass label-linear (0.9695) with ~2k instructions/item. Failure if dev accuracy ≤ 0.9695 or cost > 10k instructions.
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
H_CHOICES = [0, 8, 16, 32]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):
    n = X.shape[0]
    x = X.astype(np.float32)
    mean_x = x.mean(axis=1)
    std_x = x.std(axis=1)
    min_x = x.min(axis=1)
    max_x = x.max(axis=1)
    dx = x[:, 1:] - x[:, :-1]
    mean_dx = dx.mean(axis=1)
    std_dx = dx.std(axis=1)
    max_abs_dx = np.abs(dx).max(axis=1)
    energy_dx = (dx * dx).mean(axis=1)
    sum_abs_dx = np.abs(dx).sum(axis=1)
    ddx = dx[:, 1:] - dx[:, :-1]
    mean_ddx = ddx.mean(axis=1)
    std_ddx = ddx.std(axis=1)
    max_abs_ddx = np.abs(ddx).max(axis=1)
    energy_ddx = (ddx * ddx).mean(axis=1)
    sum_abs_ddx = np.abs(ddx).sum(axis=1)
    xc = x - mean_x[:, None]
    var_x = std_x * std_x + 1e-8
    ac1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / (var_x * 63)
    ac2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / (var_x * 62)
    ac4 = (xc[:, :-4] * xc[:, 4:]).sum(axis=1) / (var_x * 60)
    zc = ((dx[:, :-1] * dx[:, 1:]) < 0).sum(axis=1) / 62.0
    x_norm = xc / (std_x[:, None] + 1e-8)
    skew = (x_norm ** 3).mean(axis=1)
    kurt = (x_norm ** 4).mean(axis=1) - 3.0
    range_x = max_x - min_x
    feats = np.column_stack([
        mean_x, std_x, min_x, max_x,
        mean_dx, std_dx, max_abs_dx, energy_dx, sum_abs_dx,
        mean_ddx, std_ddx, max_abs_ddx, energy_ddx, sum_abs_ddx,
        ac1, ac2, ac4,
        zc,
        skew, kurt,
        range_x
    ])
    return feats.astype(np.float32)

def train_logistic(Z, y, C, H, rng):
    n, F = Z.shape
    if H:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params

def evaluate(Z, y, params, H, C):
    if H:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        W1, b1 = params
        logits = Z @ W1 + b1
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    feats_all = compute_features(X_bytes)
    split = int(n * 0.8)
    idx_train = np.arange(split)
    idx_val = np.arange(split, n)
    feats_train = feats_all[idx_train]
    y_train = y[idx_train]
    feats_val = feats_all[idx_val]
    y_val = y[idx_val]
    feat_mean = feats_train.mean(axis=0)
    feat_std = feats_train.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z_train = (feats_train - feat_mean) / feat_std
    Z_val = (feats_val - feat_mean) / feat_std
    rng = np.random.default_rng(SEED)
    best_H = 0
    best_acc = -1
    best_params = None
    for H in H_CHOICES:
        rng_i = np.random.default_rng(SEED + H * 1000)
        params = train_logistic(Z_train, y_train, C, H, rng_i)
        acc = evaluate(Z_val, y_val, params, H, C)
        if acc > best_acc:
            best_acc = acc
            best_H = H
            best_params = params
    Z_all = (feats_all - feat_mean) / feat_std
    rng_final = np.random.default_rng(SEED + best_H * 1000)
    final_params = train_logistic(Z_all, y, C, best_H, rng_final)
    F = feats_all.shape[1]
    W = best_H if best_H else C
    out = struct.pack("<5i", 0x414E4F46, card["input"]["bytes"], F, best_H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    if best_H:
        W1, b1, W2, b2 = final_params
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        W1, b1 = final_params
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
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

static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];
    float sum = 0, min_v = 255, max_v = 0;
    for (int i = 0; i < 64; i++) {
        float v = xf[i];
        sum += v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    float mean_x = sum / 64.0f;
    feat[0] = mean_x;
    feat[2] = min_v;
    feat[3] = max_v;
    feat[20] = max_v - min_v;
    float var = 0;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean_x;
        var += d * d;
    }
    float std_x = sqrtf(var / 64.0f);
    feat[1] = std_x;
    float dx[63];
    for (int i = 0; i < 63; i++) dx[i] = xf[i+1] - xf[i];
    float sum_dx = 0, sum_dx2 = 0, max_abs_dx = 0, sum_abs_dx = 0;
    for (int i = 0; i < 63; i++) {
        float v = dx[i];
        sum_dx += v;
        sum_dx2 += v * v;
        float av = fabsf(v);
        sum_abs_dx += av;
        if (av > max_abs_dx) max_abs_dx = av;
    }
    float mean_dx = sum_dx / 63.0f;
    feat[4] = mean_dx;
    feat[7] = sum_dx2 / 63.0f;
    feat[6] = max_abs_dx;
    feat[8] = sum_abs_dx;
    float var_dx = sum_dx2 / 63.0f - mean_dx * mean_dx;
    if (var_dx < 0) var_dx = 0;
    feat[5] = sqrtf(var_dx);
    float ddx[62];
    for (int i = 0; i < 62; i++) ddx[i] = dx[i+1] - dx[i];
    float sum_ddx = 0, sum_ddx2 = 0, max_abs_ddx = 0, sum_abs_ddx = 0;
    for (int i = 0; i < 62; i++) {
        float v = ddx[i];
        sum_ddx += v;
        sum_ddx2 += v * v;
        float av = fabsf(v);
        sum_abs_ddx += av;
        if (av > max_abs_ddx) max_abs_ddx = av;
    }
    float mean_ddx = sum_ddx / 62.0f;
    feat[9] = mean_ddx;
    feat[12] = sum_ddx2 / 62.0f;
    feat[11] = max_abs_ddx;
    feat[13] = sum_abs_ddx;
    float var_ddx = sum_ddx2 / 62.0f - mean_ddx * mean_ddx;
    if (var_ddx < 0) var_ddx = 0;
    feat[10] = sqrtf(var_ddx);
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean_x;
    float var_x = std_x * std_x;
    if (var_x < 1e-8f) var_x = 1e-8f;
    float ac1 = 0, ac2 = 0, ac4 = 0;
    for (int i = 0; i < 63; i++) ac1 += xc[i] * xc[i+1];
    for (int i = 0; i < 62; i++) ac2 += xc[i] * xc[i+2];
    for (int i = 0; i < 60; i++) ac4 += xc[i] * xc[i+4];
    feat[14] = ac1 / (var_x * 63.0f);
    feat[15] = ac2 / (var_x * 62.0f);
    feat[16] = ac4 / (var_x * 60.0f);
    int zc = 0;
    for (int i = 0; i < 62; i++) if (dx[i] * dx[i+1] < 0) zc++;
    feat[17] = (float)zc / 62.0f;
    float sum3 = 0, sum4 = 0;
    float inv_std = 1.0f / (std_x + 1e-8f);
    for (int i = 0; i < 64; i++) {
        float z = (xf[i] - mean_x) * inv_std;
        float z2 = z * z;
        sum3 += z2 * z;
        sum4 += z2 * z2;
    }
    feat[18] = sum3 / 64.0f;
    feat[19] = sum4 / 64.0f - 3.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F != 21) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int W = H ? H : C;
    long expected = 20 + (long)F * 4 * 2 + (long)F * W * 4 + W * 4 + (H ? (long)H * C * 4 + C * 4 : 0);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    float *feat_mean = (float *)(hd + 5);
    float *feat_std = feat_mean + F;
    float *W1 = feat_std + F;
    float *b1 = W1 + (long)F * W;
    float *W2 = b1 + W;
    float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * H + h];
                hidden[h] = sum > 0 ? sum : 0;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * C + c];
                logits[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```