```hypothesis
The three anomaly types (spike ±8σ, level shift +6σ, frequency change) produce distinct signatures in higher-order differences and local statistics that generic per-byte models miss. A tiny MLP (12→16→2) on 12 handcrafted features—global mean/var, 1st/2nd/3rd diff stats, zero-crossing rate, lag-1 autocorr, and half-window mean/var splits—will capture these signatures with far fewer operations than CNNs or large tables, targeting >0.988 dev accuracy at ~2k instructions/item. Failure means handcrafted features are insufficient for subtle anomalies.
```
```python
import json, math, struct, sys
import numpy as np

FEAT_DIM = 12
HIDDEN = 16
CLASSES = 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, FEAT_DIM), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: global mean
    f[:, 0] = x.mean(axis=1)
    # 1: global variance
    f[:, 1] = x.var(axis=1)
    # 1st diff
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    ad1 = np.abs(d1)
    f[:, 2] = ad1.max(axis=1)          # max |d1|
    f[:, 3] = ad1.mean(axis=1)         # mean |d1|
    # zero crossing rate of d1
    zc = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1)
    f[:, 4] = zc / 62.0
    # 2nd diff
    d2 = x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2]  # (n, 62)
    ad2 = np.abs(d2)
    f[:, 5] = ad2.max(axis=1)          # max |d2| (spike)
    f[:, 6] = ad2.mean(axis=1)         # mean |d2|
    # 3rd diff
    d3 = x[:, 3:] - 3*x[:, 2:-1] + 3*x[:, 1:-2] - x[:, :-3]  # (n, 61)
    ad3 = np.abs(d3)
    f[:, 7] = ad3.max(axis=1)          # max |d3| (sharp spike)
    # lag-1 autocorrelation
    ac1 = (x[:, :-1] * x[:, 1:]).sum(axis=1) / (x[:, :-1]**2).sum(axis=1).clip(min=1e-6)
    f[:, 8] = ac1
    # half-window splits
    h1, h2 = x[:, :32], x[:, 32:]
    f[:, 9] = h1.mean(axis=1) - h2.mean(axis=1)   # level shift
    f[:, 10] = h1.var(axis=1) - h2.var(axis=1)    # variance shift
    f[:, 11] = x.max(axis=1) - x.min(axis=1)      # range
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    assert card["input"]["bytes"] == 64 and card["classes"] == 2

    # compute features
    F = compute_features(X)  # (n, 12)
    # normalize features on training set
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).clip(min=1e-6).astype(np.float32)
    Z = (F - feat_mean) / feat_std  # (n, 12)

    rng = np.random.default_rng(SEED)
    # MLP: 12 -> 16 -> 2
    W1 = (rng.uniform(-1, 1, (FEAT_DIM, HIDDEN)) * math.sqrt(6.0 / FEAT_DIM)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, CLASSES)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(CLASSES, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[h <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, feat_dim, hidden, classes, feat_mean[12], feat_std[12], W1[12*16], b1[16], W2[16*2], b2[2]
    out = struct.pack("<4i", MAGIC, FEAT_DIM, HIDDEN, CLASSES)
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
    int feat_dim = hd[1], hidden = hd[2], classes = hd[3];
    if (feat_dim != 12 || hidden != 16 || classes != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (feat_dim * 2 + feat_dim * hidden + hidden + hidden * classes + classes);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += feat_dim;
    const float *feat_std  = p; p += feat_dim;
    const float *W1 = p; p += feat_dim * hidden;
    const float *b1 = p; p += hidden;
    const float *W2 = p; p += hidden * classes;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], hidden_act[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // feature 0: mean
        float sum = 0, sum2 = 0;
        for (int j = 0; j < 64; j++) { sum += xf[j]; sum2 += xf[j]*xf[j]; }
        feat[0] = sum / 64.0f;
        feat[1] = sum2 / 64.0f - feat[0]*feat[0];

        // 1st diff
        float d1[63], ad1_sum = 0, ad1_max = 0;
        for (int j = 0; j < 63; j++) { d1[j] = xf[j+1] - xf[j]; float a = fabsf(d1[j]); ad1_sum += a; if (a > ad1_max) ad1_max = a; }
        feat[2] = ad1_max;
        feat[3] = ad1_sum / 63.0f;

        // zero crossing rate of d1
        int zc = 0;
        for (int j = 1; j < 63; j++) if (d1[j] * d1[j-1] < 0) zc++;
        feat[4] = zc / 62.0f;

        // 2nd diff
        float ad2_sum = 0, ad2_max = 0;
        for (int j = 0; j < 62; j++) { float d2 = xf[j+2] - 2*xf[j+1] + xf[j]; float a = fabsf(d2); ad2_sum += a; if (a > ad2_max) ad2_max = a; }
        feat[5] = ad2_max;
        feat[6] = ad2_sum / 62.0f;

        // 3rd diff
        float ad3_max = 0;
        for (int j = 0; j < 61; j++) { float d3 = xf[j+3] - 3*xf[j+2] + 3*xf[j+1] - xf[j]; float a = fabsf(d3); if (a > ad3_max) ad3_max = a; }
        feat[7] = ad3_max;

        // lag-1 autocorrelation
        float num = 0, den = 0;
        for (int j = 0; j < 63; j++) { num += xf[j] * xf[j+1]; den += xf[j] * xf[j]; }
        feat[8] = (den > 1e-6f) ? num / den : 0.0f;

        // half-window stats
        float sum_h1 = 0, sum2_h1 = 0, sum_h2 = 0, sum2_h2 = 0;
        for (int j = 0; j < 32; j++) { sum_h1 += xf[j]; sum2_h1 += xf[j]*xf[j]; }
        for (int j = 32; j < 64; j++) { sum_h2 += xf[j]; sum2_h2 += xf[j]*xf[j]; }
        float mean_h1 = sum_h1 / 32.0f, mean_h2 = sum_h2 / 32.0f;
        float var_h1 = sum2_h1 / 32.0f - mean_h1*mean_h1;
        float var_h2 = sum2_h2 / 32.0f - mean_h2*mean_h2;
        feat[9] = mean_h1 - mean_h2;
        feat[10] = var_h1 - var_h2;

        // range
        float mn = xf[0], mx = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < mn) mn = xf[j]; if (xf[j] > mx) mx = xf[j]; }
        feat[11] = mx - mn;

        // normalize
        for (int j = 0; j < 12; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];

        // MLP forward: 12 -> 16 (ReLU) -> 2
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int j = 0; j < 12; j++) acc += feat[j] * W1[j * 16 + h];
            hidden_act[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 16; h++) acc += hidden_act[h] * W2[h * 2 + c];
            logits[c] = acc;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```