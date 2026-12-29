```hypothesis
Family: diff-mlp. Anomalies (spike, level shift, frequency change) create distinct signatures in higher-order differences of the 64-sample sinusoid. A 21-feature vector (mean, std, max|·|, kurtosis of raw + 4 difference orders, plus zero-crossing rate) fed to a 32-unit ReLU MLP captures these non-linear temporal patterns better than per-byte linear models. Expected dev accuracy >0.98; failure if <0.97.
```
```python
import json, math, struct, sys
import numpy as np

H = 32
F = 21
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x4D464944  # 'DIFM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):
    feats = []
    signals = [x]
    for _ in range(4):
        signals.append(np.diff(signals[-1]))
    for s in signals:
        mu = s.mean()
        sd = s.std()
        max_abs = np.max(np.abs(s))
        if sd > 1e-8:
            kurt = np.mean(((s - mu) / sd) ** 4) - 3.0
        else:
            kurt = 0.0
        feats.extend([mu, sd, max_abs, kurt])
    zc = np.sum(x[:-1] * x[1:] < 0) / (len(x) - 1)
    feats.append(zc)
    return np.array(feats, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    train_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = train_bytes.shape[0]

    X_float = (train_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    feat_list = [extract_features(X_float[i]) for i in range(n)]
    X = np.stack(feat_list)

    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0)
    feat_std[feat_std < 1e-8] = 1.0
    X_norm = (X - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_norm[idx], y[idx]
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yb)
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0
            grad_W1 = xb.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    feat_inv_std = 1.0 / feat_std
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_inv_std.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x4D464944) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 21) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * (2L*F + (long)H*(F+1+C) + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_inv_std = feat_mean + F;
    const float *W1 = feat_inv_std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *x_f = malloc(sizeof(float) * 64);
    float *d1 = malloc(sizeof(float) * 63);
    float *d2 = malloc(sizeof(float) * 62);
    float *d3 = malloc(sizeof(float) * 61);
    float *d4 = malloc(sizeof(float) * 60);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int j = 0; j < 64; j++) {
            x_f[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        for (int j = 0; j < 63; j++) d1[j] = x_f[j+1] - x_f[j];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        for (int j = 0; j < 61; j++) d3[j] = d2[j+1] - d2[j];
        for (int j = 0; j < 60; j++) d4[j] = d3[j+1] - d3[j];

        float *signals[5] = {x_f, d1, d2, d3, d4};
        int lens[5] = {64, 63, 62, 61, 60};
        int feat_idx = 0;

        for (int s = 0; s < 5; s++) {
            float *sig = signals[s];
            int len = lens[s];
            float sum = 0.0f;
            for (int j = 0; j < len; j++) sum += sig[j];
            float mean = sum / len;
            float sum_sq = 0.0f, max_abs = 0.0f;
            for (int j = 0; j < len; j++) {
                float diff = sig[j] - mean;
                sum_sq += diff * diff;
                float absv = sig[j] >= 0 ? sig[j] : -sig[j];
                if (absv > max_abs) max_abs = absv;
            }
            float std = sqrtf(sum_sq / len);
            float kurt = 0.0f;
            if (std > 1e-8f) {
                float sum4 = 0.0f;
                for (int j = 0; j < len; j++) {
                    float z = (sig[j] - mean) / std;
                    float z2 = z * z;
                    sum4 += z2 * z2;
                }
                kurt = sum4 / len - 3.0f;
            }
            feat[feat_idx++] = mean;
            feat[feat_idx++] = std;
            feat[feat_idx++] = max_abs;
            feat[feat_idx++] = kurt;
        }
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            if (x_f[j] * x_f[j+1] < 0) zc++;
        }
        feat[feat_idx++] = (float)zc / 63.0f;

        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - feat_mean[f]) * feat_inv_std[f];
        }

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) {
                sum += feat[f] * W1[(long)f * H + h];
            }
            hidden[h] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```