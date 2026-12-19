```hypothesis
Family: label-anom (specialized anomaly detector). The task injects three distinct anomaly types (spike, level shift, frequency change) into 64-sample sinusoids. A small MLP on 12 handcrafted temporal features (mean, std, max diff, autocorrelations, half-window means) directly targets these patterns, outperforming per-byte linear models. Failure mode: if features are insufficiently discriminative or MLP overfits the 10% anomaly rate, dev accuracy will not beat label-linear.
```
```python
"""label-anom: anomaly detector on 12 temporal features + 2-layer MLP (12->16->2).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H, C = 16, 2
D_FEAT = 12  # number of engineered features
MAGIC = 0x414E4F4D  # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8 -> (n, 12) float32
    n = X.shape[0]
    f = np.zeros((n, D_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean, 1: std
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    # 2: max, 3: min
    f[:, 2] = x.max(axis=1)
    f[:, 3] = x.min(axis=1)
    # 4: max abs first diff
    d1 = np.abs(x[:, 1:] - x[:, :-1])
    f[:, 4] = d1.max(axis=1)
    # 5: max abs second diff
    d2 = np.abs(x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2])
    f[:, 5] = d2.max(axis=1)
    # 6: mean first half - mean second half (level shift)
    f[:, 6] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 7-10: autocorr at lag 1,2,4,8 (normalized by variance)
    for idx, lag in enumerate([1, 2, 4, 8]):
        if lag < 64:
            num = (x[:, :-lag] * x[:, lag:]).mean(axis=1)
            den = (x * x).mean(axis=1) + 1e-6
            f[:, 7+idx] = num / den
    # 11: max abs value (spike magnitude)
    f[:, 11] = np.maximum(np.abs(f[:, 2]), np.abs(f[:, 3]))
    return f

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Feature engineering
    F = compute_features(X)  # (n, 12)
    # Z-score features
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Init weights: 12->16->2
    W1 = (rng.uniform(-1, 1, (D_FEAT, H)) * math.sqrt(6.0 / D_FEAT)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gh = g @ W2.T
            gh[a <= 0] = 0
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(axis=0),
                h.T @ g + L2 * W2,
                g.sum(axis=0)
            ]
            t = 1  # simple Adam step counter per batch (approximate)
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, D_FEAT, H, C, feat_mean[12], feat_std[12], W1[12*16], b1[16], W2[16*2], b2[2]
    out = struct.pack("<4i", MAGIC, D_FEAT, H, C)
    out += feat_mean.tobytes() + feat_std.tobytes()
    out += W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-anom infer: ./infer weights.bin in.rec N
 * 12 temporal features + 2-layer MLP (12->16 ReLU -> 2). */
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
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (D != 12 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (2*D + D*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += D;
    const float *feat_std  = p; p += D;
    const float *W1 = p; p += D * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], hidden[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute 12 features from 64 bytes
        float sum = 0, sum2 = 0;
        float maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v*v;
            if (v > maxv) maxv = v; if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2/64.0f - mean*mean);
        if (std < 1e-6f) std = 1e-6f;

        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;

        // max abs first diff
        float max_d1 = 0;
        for (int j = 1; j < 64; j++) {
            float d = fabsf(xi[j] - xi[j-1]);
            if (d > max_d1) max_d1 = d;
        }
        feat[4] = max_d1;

        // max abs second diff
        float max_d2 = 0;
        for (int j = 2; j < 64; j++) {
            float d = fabsf(xi[j] - 2*xi[j-1] + xi[j-2]);
            if (d > max_d2) max_d2 = d;
        }
        feat[5] = max_d2;

        // mean first half - mean second half
        float sum_fh = 0, sum_sh = 0;
        for (int j = 0; j < 32; j++) sum_fh += xi[j];
        for (int j = 32; j < 64; j++) sum_sh += xi[j];
        feat[6] = sum_fh/32.0f - sum_sh/32.0f;

        // autocorr lag 1,2,4,8
        float mean_sq = sum2 / 64.0f;
        for (int li = 0; li < 4; li++) {
            int lag = (li==0)?1:(li==1)?2:(li==2)?4:8;
            float num = 0;
            for (int j = 0; j < 64 - lag; j++) num += xi[j] * xi[j+lag];
            num /= (64 - lag);
            feat[7+li] = num / (mean_sq + 1e-6f);
        }

        // max abs value
        feat[11] = fmaxf(fabsf(maxv), fabsf(minv));

        // Normalize
        for (int d = 0; d < 12; d++) {
            feat[d] = (feat[d] - feat_mean[d]) / feat_std[d];
        }

        // MLP forward: 12->16 ReLU -> 2
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int d = 0; d < 12; d++) acc += feat[d] * W1[d*16 + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 16; h++) acc += hidden[h] * W2[h*2 + c];
            logits[c] = acc;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```