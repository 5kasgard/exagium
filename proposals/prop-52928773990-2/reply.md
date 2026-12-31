```hypothesis
The "tsmlp" family computes 20 handcrafted time-series features (mean, std, differences, autocorrelations, local statistics) tailored to the three anomaly types (spike, level shift, frequency change) and feeds them into a 16-unit ReLU MLP. This should capture non-linear patterns better than a linear model on raw bytes while keeping inference fast (~352 multiply-adds + feature extraction). If dev accuracy does not exceed ~0.97 or instruction count exceeds ~10k/item, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

H = 16
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 200
F = 20
C = 2
D = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):
    x = x.astype(np.float32)
    feats = np.zeros(F, dtype=np.float32)
    mean = x.mean()
    feats[0] = mean
    std = x.std()
    feats[1] = std
    feats[2] = x.max()
    feats[3] = x.min()
    diff1 = x[1:] - x[:-1]
    abs_diff1 = np.abs(diff1)
    feats[4] = abs_diff1.mean()
    feats[5] = abs_diff1.max()
    diff2 = diff1[1:] - diff1[:-1]
    abs_diff2 = np.abs(diff2)
    feats[6] = abs_diff2.mean()
    feats[7] = abs_diff2.max()
    zero_cross = ((diff1[:-1] * diff1[1:]) < 0).sum()
    feats[8] = zero_cross
    xc = x - mean
    denom = (xc * xc).sum()
    if denom == 0:
        feats[9:13] = 0.0
    else:
        for lag in range(1, 5):
            num = (xc[:-lag] * xc[lag:]).sum()
            feats[8 + lag] = num / denom
    feats[13] = diff1.mean()
    feats[14] = diff1.var()
    feats[15] = diff2.var()
    if std > 0:
        feats[16] = ((xc**3).mean()) / (std**3)
        feats[17] = ((xc**4).mean()) / (std**4) - 3.0
    else:
        feats[16] = 0.0
        feats[17] = 0.0
    local_vars = []
    local_means = []
    for i in range(0, D, 8):
        window = x[i:i+8]
        local_vars.append(window.var())
        local_means.append(window.mean())
    feats[18] = max(local_vars)
    feats[19] = max(local_means) - min(local_means)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    X = np.frombuffer(b"".join(train_in), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in train_key], dtype=np.int64)
    n_samples = X.shape[0]
    print("Extracting features...", file=sys.stderr)
    X_feat = np.zeros((n_samples, F), dtype=np.float32)
    for i in range(n_samples):
        X_feat[i] = extract_features(X[i])
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X_norm = (X_feat - feat_mean) / feat_std
    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0, math.sqrt(2.0 / F), size=(F, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n_samples)
        for s in range(0, n_samples, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            h = x_batch @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_logits /= len(y_batch)
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x_batch.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        if epoch % 50 == 0:
            h = X_norm @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(n_samples), y] + 1e-12).mean()
            print(f"Epoch {epoch}, loss {loss:.4f}", file=sys.stderr)
    magic = 0x54534D4C
    out = struct.pack("<4i", magic, F, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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

#define F 20
#define H 16
#define C 2
#define D 64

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

static void extract_features(const unsigned char *x, float *feats) {
    float xf[D];
    float sum = 0.0f;
    for (int i = 0; i < D; i++) {
        xf[i] = (float)x[i];
        sum += xf[i];
    }
    float mean = sum / D;
    feats[0] = mean;
    float var = 0.0f;
    for (int i = 0; i < D; i++) {
        float d = xf[i] - mean;
        var += d * d;
    }
    var /= D;
    float std = sqrtf(var);
    feats[1] = std;
    float maxv = xf[0], minv = xf[0];
    for (int i = 1; i < D; i++) {
        if (xf[i] > maxv) maxv = xf[i];
        if (xf[i] < minv) minv = xf[i];
    }
    feats[2] = maxv;
    feats[3] = minv;
    float diff1[D-1], abs_diff1[D-1];
    for (int i = 0; i < D-1; i++) {
        diff1[i] = xf[i+1] - xf[i];
        abs_diff1[i] = fabsf(diff1[i]);
    }
    float sum_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < D-1; i++) {
        sum_abs_diff1 += abs_diff1[i];
        if (abs_diff1[i] > max_abs_diff1) max_abs_diff1 = abs_diff1[i];
    }
    feats[4] = sum_abs_diff1 / (D-1);
    feats[5] = max_abs_diff1;
    float diff2[D-2], abs_diff2[D-2];
    for (int i = 0; i < D-2; i++) {
        diff2[i] = diff1[i+1] - diff1[i];
        abs_diff2[i] = fabsf(diff2[i]);
    }
    float sum_abs_diff2 = 0.0f, max_abs_diff2 = 0.0f;
    for (int i = 0; i < D-2; i++) {
        sum_abs_diff2 += abs_diff2[i];
        if (abs_diff2[i] > max_abs_diff2) max_abs_diff2 = abs_diff2[i];
    }
    feats[6] = sum_abs_diff2 / (D-2);
    feats[7] = max_abs_diff2;
    int zero_cross = 0;
    for (int i = 0; i < D-2; i++) {
        if (diff1[i] * diff1[i+1] < 0.0f) zero_cross++;
    }
    feats[8] = (float)zero_cross;
    float xc[D];
    for (int i = 0; i < D; i++) xc[i] = xf[i] - mean;
    float denom = 0.0f;
    for (int i = 0; i < D; i++) denom += xc[i] * xc[i];
    if (denom == 0.0f) {
        for (int lag = 1; lag <= 4; lag++) feats[8+lag] = 0.0f;
    } else {
        for (int lag = 1; lag <= 4; lag++) {
            float num = 0.0f;
            for (int i = 0; i < D - lag; i++) num += xc[i] * xc[i+lag];
            feats[8+lag] = num / denom;
        }
    }
    float sum_diff1 = 0.0f;
    for (int i = 0; i < D-1; i++) sum_diff1 += diff1[i];
    feats[13] = sum_diff1 / (D-1);
    float mean_diff1 = feats[13];
    float var_diff1 = 0.0f;
    for (int i = 0; i < D-1; i++) {
        float d = diff1[i] - mean_diff1;
        var_diff1 += d * d;
    }
    feats[14] = var_diff1 / (D-1);
    float mean_diff2 = 0.0f;
    for (int i = 0; i < D-2; i++) mean_diff2 += diff2[i];
    mean_diff2 /= (D-2);
    float var_diff2 = 0.0f;
    for (int i = 0; i < D-2; i++) {
        float d = diff2[i] - mean_diff2;
        var_diff2 += d * d;
    }
    feats[15] = var_diff2 / (D-2);
    if (std > 0.0f) {
        float sum3 = 0.0f;
        for (int i = 0; i < D; i++) {
            float d = xc[i];
            sum3 += d * d * d;
        }
        feats[16] = (sum3 / D) / (std * std * std);
    } else {
        feats[16] = 0.0f;
    }
    if (std > 0.0f) {
        float sum4 = 0.0f;
        for (int i = 0; i < D; i++) {
            float d = xc[i];
            sum4 += d * d * d * d;
        }
        feats[17] = (sum4 / D) / (std * std * std * std) - 3.0f;
    } else {
        feats[17] = 0.0f;
    }
    float local_vars[8], local_means[8];
    for (int w = 0; w < 8; w++) {
        float wsum = 0.0f;
        for (int i = 0; i < 8; i++) wsum += xf[w*8 + i];
        float wmean = wsum / 8.0f;
        local_means[w] = wmean;
        float wvar = 0.0f;
        for (int i = 0; i < 8; i++) {
            float d = xf[w*8 + i] - wmean;
            wvar += d * d;
        }
        local_vars[w] = wvar / 8.0f;
    }
    float max_var = local_vars[0], max_mean = local_means[0], min_mean = local_means[0];
    for (int w = 1; w < 8; w++) {
        if (local_vars[w] > max_var) max_var = local_vars[w];
        if (local_means[w] > max_mean) max_mean = local_means[w];
        if (local_means[w] < min_mean) min_mean = local_means[w];
    }
    feats[18] = max_var;
    feats[19] = max_mean - min_mean;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wdata = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wdata;
    if (nw < 16 || hd[0] != 0x54534D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int f = hd[1], h = hd[2], c = hd[3];
    if (f != F || h != H || c != C) { fprintf(stderr, "bad weights dimensions\n"); return 3; }
    long expected = 16 + 4L * (2L*F + (long)F*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *feat_mean = (float *)(hd + 4);
    float *feat_std = feat_mean + F;
    float *W1 = feat_std + F;
    float *b1 = W1 + (long)F * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[F], norm_feats[F], hidden[H], logits[C];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        extract_features(xi, feats);
        for (int j = 0; j < F; j++) norm_feats[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int j = 0; j < F; j++) sum += norm_feats[j] * W1[(long)j * H + u];
            hidden[u] = sum > 0.0f ? sum : 0.0f;
        }
        for (int cl = 0; cl < C; cl++) {
            float sum = b2[cl];
            for (int u = 0; u < H; u++) sum += hidden[u] * W2[(long)u * C + cl];
            logits[cl] = sum;
        }
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```