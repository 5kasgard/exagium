```hypothesis
Family: label-featmlp (handcrafted statistical features + tiny MLP).
Why: The anomaly types (spike, level shift, frequency change) manifest as clear changes in mean, variance, difference distributions, and zero-crossing rate. A small set of 10 interpretable features captures these, and a 16-unit ReLU MLP on top adds negligible CPU cost while modeling non-linear interactions that linear models miss.
Failure signal: If dev accuracy ≤ 0.9695 (label-linear's best) or instructions/item exceed 10k, the feature set or model size is not paying off.
```

```python
"""label-featmlp: handcrafted features + 1-hidden-layer MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (10): mean, std, mean|diff1|, std diff1, max diff1, min diff1, zero-crossings diff1,
               mean diff2, std diff2, autocorr lag1.
MLP: 10 -> 16 ReLU -> 2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x46454154, n_feat=10, H=16, C=2; float32 feat_mu[10], feat_sd[10],
         W1[10,16], b1[16], W2[16,2], b2[2] (row-major)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT, H, C = 10, 16, 2
MAGIC = 0x46454154  # 'FEAT'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_feats(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean, 1: std
    f[:,0] = x.mean(axis=1)
    f[:,1] = x.std(axis=1)
    # first differences
    d1 = x[:,1:] - x[:,:-1]          # (n, 63)
    ad1 = np.abs(d1)
    f[:,2] = ad1.mean(axis=1)        # mean |diff1|
    f[:,3] = d1.std(axis=1)          # std diff1
    f[:,4] = d1.max(axis=1)          # max diff1
    f[:,5] = d1.min(axis=1)          # min diff1
    # zero crossings of diff1
    signs = np.sign(d1)
    zc = ((signs[:,1:] * signs[:,:-1]) < 0).sum(axis=1)
    f[:,6] = zc.astype(np.float32)
    # second differences
    d2 = d1[:,1:] - d1[:,:-1]        # (n, 62)
    f[:,7] = d2.mean(axis=1)
    f[:,8] = d2.std(axis=1)
    # autocorrelation lag 1 of original signal
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:,:-1] * xm[:,1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    f[:,9] = num / den
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    feats = extract_feats(X)
    mu = feats.mean(axis=0)
    sd = feats.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((feats - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (N_FEAT, H)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            h = np.maximum(z @ W1 + b1, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (h > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(axis=0),
                h.T @ g + L2 * W2,
                g.sum(axis=0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, N_FEAT, H, C)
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
/* label-featmlp infer: ./infer weights.bin in.rec N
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 10 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expect = 16 + 4L*(n_feat*2 + n_feat*H + H + H*C + C);
    if (nw != (long)expect) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expect); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + n_feat;
    const float *W1 = sd + n_feat;
    const float *b1 = W1 + (long)n_feat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], hidden[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* compute features */
        float sum = 0, sum2 = 0;
        for (int j = 0; j < 64; j++) { float v = xi[j]; sum += v; sum2 += v*v; }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2/64.0f - mean*mean);
        feat[0] = mean; feat[1] = std;

        float d1[63], ad1_sum = 0, d1_max = -1e9, d1_min = 1e9, d1_sum = 0, d1_sum2 = 0;
        for (int j = 0; j < 63; j++) {
            float d = xi[j+1] - xi[j];
            d1[j] = d;
            ad1_sum += fabsf(d);
            if (d > d1_max) d1_max = d;
            if (d < d1_min) d1_min = d;
            d1_sum += d; d1_sum2 += d*d;
        }
        feat[2] = ad1_sum / 63.0f;
        float d1_mean = d1_sum / 63.0f;
        feat[3] = sqrtf(d1_sum2/63.0f - d1_mean*d1_mean);
        feat[4] = d1_max; feat[5] = d1_min;

        int zc = 0;
        for (int j = 0; j < 62; j++) {
            float a = d1[j], b = d1[j+1];
            if ((a > 0 && b < 0) || (a < 0 && b > 0)) zc++;
        }
        feat[6] = (float)zc;

        float d2_sum = 0, d2_sum2 = 0;
        for (int j = 0; j < 62; j++) {
            float d = d1[j+1] - d1[j];
            d2_sum += d; d2_sum2 += d*d;
        }
        float d2_mean = d2_sum / 62.0f;
        feat[7] = d2_mean;
        feat[8] = sqrtf(d2_sum2/62.0f - d2_mean*d2_mean);

        float num = 0, den = 0;
        for (int j = 0; j < 63; j++) {
            float a = xi[j] - mean, b = xi[j+1] - mean;
            num += a*b; den += a*a;
        }
        feat[9] = (den > 0) ? num/den : 0.0f;

        /* normalize */
        for (int j = 0; j < 10; j++) feat[j] = (feat[j] - mu[j]) / sd[j];

        /* MLP forward */
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < 10; j++) acc += feat[j] * W1[j*H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h*C + c];
            logits[c] = acc;
        }
        /* argmax */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```