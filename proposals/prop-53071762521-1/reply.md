```hypothesis
Propose featmlp2: a feature-MLP that augments the 64 raw bytes with 16 handcrafted time-series features (mean, std, min, max, range, 1st/2nd difference statistics, zero-crossings) normalized per-feature, then a single ReLU hidden layer (16 units) and softmax. The handcrafted features explicitly target the three anomaly types (spike, level shift, frequency change) and are cheap to compute. This should surpass label-linear (0.9695) and approach the 0.9880 frontier at lower cost than the unnamed 51k-instruction model. If dev accuracy ≤ 0.980, the feature set is insufficient.
```

```python
"""featmlp2: 64 raw bytes + 16 handcrafted features -> 1-hidden-layer MLP (16 ReLU) -> 2-class softmax.
train.py: deterministic, single-thread, stdlib+numpy. Weights format: magic 0x464D4C32, d=80, H=16, C=2,
float32 means[80], stds[80], W1[80*16], b1[16], W2[16*2], b2[2]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feats = np.zeros((n, 80), dtype=np.float32)
    x = X.astype(np.float32)
    # raw normalized to [-1,1]
    feats[:, :64] = (x - 127.5) / 127.5
    # handcrafted
    mean = x.mean(axis=1)
    std = x.std(axis=1) + 1e-6
    mx = x.max(axis=1)
    mn = x.min(axis=1)
    diff1 = np.diff(x, axis=1)  # (n,63)
    diff2 = np.diff(diff1, axis=1)  # (n,62)
    feats[:, 64] = mean
    feats[:, 65] = std
    feats[:, 66] = mx
    feats[:, 67] = mn
    feats[:, 68] = mx - mn
    feats[:, 69] = diff1.mean(axis=1)
    feats[:, 70] = diff1.std(axis=1)
    feats[:, 71] = diff1.max(axis=1)
    feats[:, 72] = diff1.min(axis=1)
    feats[:, 73] = np.abs(diff1).mean(axis=1)
    feats[:, 74] = diff2.mean(axis=1)
    feats[:, 75] = diff2.std(axis=1)
    feats[:, 76] = diff2.max(axis=1)
    feats[:, 77] = diff2.min(axis=1)
    feats[:, 78] = np.abs(diff2).mean(axis=1)
    zero_cross = ((diff1[:, :-1] * diff1[:, 1:]) < 0).sum(axis=1)
    feats[:, 79] = zero_cross.astype(np.float32)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # feature extraction
    X = extract_features(X_raw)
    n, d = X.shape
    # per-feature normalization
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Z = ((X - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    # init
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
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
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights
    magic = 0x464D4C32  # 'FML2'
    out = struct.pack("<4i", magic, d, H, C)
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
/* featmlp2 infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights: magic 0x464D4C32, d=80, H=16, C=2, means[80], stds[80], W1[80*16], b1[16], W2[16*2], b2[2]. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 80 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (2L * d + (long)d * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *means = (const float *)(hd + 4);
    const float *stds = means + d;
    const float *W1 = stds + d;
    const float *b1 = W1 + (long)d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // raw features 0..63: (x - 127.5)/127.5
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = xi[0], minv = xi[0];
        for (int j = 0; j < 64; j++) {
            float v = (xi[j] - 127.5f) / 127.5f;
            feat[j] = v;
            sum += xi[j];
            if (xi[j] > maxv) maxv = xi[j];
            if (xi[j] < minv) minv = xi[j];
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = xi[j] - mean;
            sum2 += d * d;
        }
        float std = sqrtf(sum2 / 64.0f) + 1e-6f;
        float diff1[63];
        for (int j = 0; j < 63; j++) diff1[j] = (float)(xi[j+1] - xi[j]);
        float diff1_mean = 0, diff1_std = 0, diff1_max = diff1[0], diff1_min = diff1[0], diff1_abs = 0;
        for (int j = 0; j < 63; j++) {
            diff1_mean += diff1[j];
            if (diff1[j] > diff1_max) diff1_max = diff1[j];
            if (diff1[j] < diff1_min) diff1_min = diff1[j];
            diff1_abs += fabsf(diff1[j]);
        }
        diff1_mean /= 63.0f;
        for (int j = 0; j < 63; j++) diff1_std += (diff1[j] - diff1_mean) * (diff1[j] - diff1_mean);
        diff1_std = sqrtf(diff1_std / 63.0f);
        diff1_abs /= 63.0f;

        float diff2[62];
        for (int j = 0; j < 62; j++) diff2[j] = diff1[j+1] - diff1[j];
        float diff2_mean = 0, diff2_std = 0, diff2_max = diff2[0], diff2_min = diff2[0], diff2_abs = 0;
        for (int j = 0; j < 62; j++) {
            diff2_mean += diff2[j];
            if (diff2[j] > diff2_max) diff2_max = diff2[j];
            if (diff2[j] < diff2_min) diff2_min = diff2[j];
            diff2_abs += fabsf(diff2[j]);
        }
        diff2_mean /= 62.0f;
        for (int j = 0; j < 62; j++) diff2_std += (diff2[j] - diff2_mean) * (diff2[j] - diff2_mean);
        diff2_std = sqrtf(diff2_std / 62.0f);
        diff2_abs /= 62.0f;

        int zero_cross = 0;
        for (int j = 0; j < 62; j++) if (diff1[j] * diff1[j+1] < 0) zero_cross++;

        feat[64] = mean; feat[65] = std; feat[66] = maxv; feat[67] = minv; feat[68] = maxv - minv;
        feat[69] = diff1_mean; feat[70] = diff1_std; feat[71] = diff1_max; feat[72] = diff1_min; feat[73] = diff1_abs;
        feat[74] = diff2_mean; feat[75] = diff2_std; feat[76] = diff2_max; feat[77] = diff2_min; feat[78] = diff2_abs;
        feat[79] = (float)zero_cross;

        // normalize
        for (int j = 0; j < d; j++) feat[j] = (feat[j] - means[j]) / stds[j];

        // hidden layer
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < d; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        // output
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```