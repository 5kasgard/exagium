```hypothesis
Family: diffwin-mlp. Anomalies in noisy sinusoids (spike, level shift, freq change) manifest as localized disruptions in first/second differences. This model computes 54 robust window statistics on differences (7×4 on d1, 6×4 on d2, 2 global max-abs), then classifies with a 1-hidden-layer MLP (32 ReLU units). Differences remove the sinusoid baseline; window stats capture anomaly signatures invariantly across phases. Beats label-linear by using physics-informed features instead of raw positional lookups. Fails if feature distributions shift between train/dev or if 54 features + MLP overfit the 4000 train samples (accuracy < 0.98).
```
```python
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44464D4C  # "DFML"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    d1 = Xf[:, 1:] - Xf[:, :-1]           # (n, 63)
    d2 = d1[:, 1:] - d1[:, :-1]           # (n, 62)
    feats = []
    # 7 windows of 9 on d1
    for w in range(7):
        seg = d1[:, w*9:(w+1)*9]
        feats.append(seg.mean(axis=1))
        feats.append(seg.std(axis=1))
        feats.append(seg.max(axis=1))
        feats.append(seg.min(axis=1))
    # 6 windows on d2: 10,10,10,10,10,12
    d2_splits = [d2[:, 0:10], d2[:, 10:20], d2[:, 20:30],
                 d2[:, 30:40], d2[:, 40:50], d2[:, 50:62]]
    for seg in d2_splits:
        feats.append(seg.mean(axis=1))
        feats.append(seg.std(axis=1))
        feats.append(seg.max(axis=1))
        feats.append(seg.min(axis=1))
    # global max abs
    feats.append(np.abs(d1).max(axis=1))
    feats.append(np.abs(d2).max(axis=1))
    return np.column_stack(feats).astype(np.float32)  # (n, 54)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # feature extraction
    Z = extract_features(X)
    n, F = Z.shape

    # standardize on train
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    # split last 20% for tuning (validation)
    val_size = n // 5
    tr_idx = np.arange(n - val_size)
    va_idx = np.arange(n - val_size, n)
    Ztr, ytr = Z[tr_idx], y[tr_idx]
    Zva, yva = Z[va_idx], y[va_idx]

    rng = np.random.default_rng(SEED)
    # init
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    best_acc = -1.0
    best_params = None
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(tr_idx)))
    for _ in range(epochs):
        order = rng.permutation(len(tr_idx))
        for s in range(0, len(tr_idx), BATCH):
            idx = order[s:s + BATCH]
            z, yy = Ztr[idx], ytr[idx]
            h = np.maximum(z @ W1 + b1, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (h > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # validate
        h = np.maximum(Zva @ W1 + b1, 0)
        pred = (h @ W2 + b2).argmax(axis=1)
        acc = (pred == yva).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    # retrain on all data with best params (or just use best_params)
    W1, b1, W2, b2 = best_params

    # export weights
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x44464D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 54) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L*F + (long)F*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // first differences (63)
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        // second differences (62)
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];

        int f = 0;
        // 7 windows of 9 on d1
        for (int w = 0; w < 7; w++) {
            int start = w * 9;
            float sum = 0, sum2 = 0, mx = -1e30, mn = 1e30;
            for (int j = 0; j < 9; j++) {
                float v = d1[start + j];
                sum += v; sum2 += v*v;
                if (v > mx) mx = v;
                if (v < mn) mn = v;
            }
            float mean = sum / 9.0f;
            float std = sqrtf(fmaxf(0.0f, sum2 / 9.0f - mean*mean));
            feat[f++] = mean; feat[f++] = std; feat[f++] = mx; feat[f++] = mn;
        }
        // 6 windows on d2
        int d2_starts[6] = {0, 10, 20, 30, 40, 50};
        int d2_lens[6] = {10, 10, 10, 10, 10, 12};
        for (int w = 0; w < 6; w++) {
            int start = d2_starts[w], len = d2_lens[w];
            float sum = 0, sum2 = 0, mx = -1e30, mn = 1e30;
            for (int j = 0; j < len; j++) {
                float v = d2[start + j];
                sum += v; sum2 += v*v;
                if (v > mx) mx = v;
                if (v < mn) mn = v;
            }
            float mean = sum / len;
            float std = sqrtf(fmaxf(0.0f, sum2 / len - mean*mean));
            feat[f++] = mean; feat[f++] = std; feat[f++] = mx; feat[f++] = mn;
        }
        // global max abs
        float max_abs_d1 = 0, max_abs_d2 = 0;
        for (int j = 0; j < 63; j++) { float v = fabsf(d1[j]); if (v > max_abs_d1) max_abs_d1 = v; }
        for (int j = 0; j < 62; j++) { float v = fabsf(d2[j]); if (v > max_abs_d2) max_abs_d2 = v; }
        feat[f++] = max_abs_d1; feat[f++] = max_abs_d2;

        // normalize
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - mu[j]) / sd[j];

        // hidden layer: ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```