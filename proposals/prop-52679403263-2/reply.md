```hypothesis
Family: label-statmlp. Handcrafted statistical features (mean, std, min, max, diff stats, autocorrelations) capture anomaly types (spikes, level shifts, frequency changes) better than raw bytes. A tiny MLP (10→16→2) on these features should exceed linear accuracy at far lower cost (≈200 multiply-adds/item). Failure would show if features are insufficiently discriminative or MLP overfits the 10% anomaly rate.
```
```python
"""label-statmlp: statistical features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
HIDDEN = 16
NUM_FEAT = 10
NUM_CLASSES = 2
MAGIC = 0x54415453  # "STAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_bytes):  # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float64)
    feats = np.zeros((n, NUM_FEAT), dtype=np.float64)
    for i in range(n):
        x = X[i]
        feats[i, 0] = x.mean()
        feats[i, 1] = x.std()
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        diff = np.abs(np.diff(x))
        feats[i, 4] = diff.mean()
        feats[i, 5] = diff.max()
        diff2 = np.abs(x[2:] - 2*x[1:-1] + x[:-2])
        feats[i, 6] = diff2.mean()
        # autocorrelations
        xc = x - x.mean()
        var = (xc * xc).sum()
        if var > 0:
            feats[i, 7] = (xc[:-1] * xc[1:]).sum() / var
            feats[i, 8] = (xc[:-2] * xc[2:]).sum() / var
            feats[i, 9] = (xc[:-3] * xc[3:]).sum() / var
        else:
            feats[i, 7:10] = 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # compute features
    feats = compute_features(X_bytes)

    # normalization stats on full training set
    f_mean = feats.mean(axis=0)
    f_std = feats.std(axis=0)
    f_std[f_std == 0] = 1.0
    feats_norm = (feats - f_mean) / f_std
    Z = feats_norm.astype(np.float32)

    rng = np.random.default_rng(SEED)
    # MLP: 10 -> HIDDEN -> 2
    W1 = (rng.uniform(-1, 1, (NUM_FEAT, HIDDEN)) * math.sqrt(6.0 / NUM_FEAT)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, NUM_CLASSES)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(NUM_CLASSES, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a1 = z @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g2 = (probs / len(yy)).astype(np.float32)
            # backprop
            grad_W2 = h.T @ g2 + L2 * W2
            grad_b2 = g2.sum(axis=0)
            gh = g2 @ W2.T
            gh[a1 <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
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

    # pack weights
    out = struct.pack("<4i", MAGIC, NUM_FEAT, HIDDEN, NUM_CLASSES)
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
/* label-statmlp infer: ./infer weights.bin in.rec N
 * Computes 10 statistical features per 64-byte window, normalizes, runs 10->16->2 MLP. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x54415453) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_feat = hd[1], hidden = hd[2], nclass = hd[3];
    if (num_feat != 10 || hidden != 16 || nclass != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (num_feat * 2 + num_feat * hidden + hidden + hidden * nclass + nclass);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *f_mean = ptr; ptr += num_feat;
    const float *f_std = ptr; ptr += num_feat;
    const float *W1 = ptr; ptr += num_feat * hidden;
    const float *b1 = ptr; ptr += hidden;
    const float *W2 = ptr; ptr += hidden * nclass;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], hidden_act[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features on uint8 xi[64]
        double sum = 0, sum2 = 0;
        int minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            int v = xi[j];
            sum += v; sum2 += (double)v * v;
            if (v < minv) minv = v; if (v > maxv) maxv = v;
        }
        double mean = sum / 64.0;
        double variance = sum2 / 64.0 - mean * mean;
        double std = variance > 0 ? sqrt(variance) : 0.0;

        double diff_sum = 0, diff_max = 0;
        for (int j = 0; j < 63; j++) {
            int d = abs(xi[j+1] - xi[j]);
            diff_sum += d; if (d > diff_max) diff_max = d;
        }
        double diff2_sum = 0;
        for (int j = 0; j < 62; j++) {
            int d = abs(xi[j+2] - 2*xi[j+1] + xi[j]);
            diff2_sum += d;
        }
        double xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xi[j] - mean;
        double var_sum = 0;
        for (int j = 0; j < 64; j++) var_sum += xc[j] * xc[j];
        double ac1 = 0, ac2 = 0, ac3 = 0;
        if (var_sum > 0) {
            for (int j = 0; j < 63; j++) ac1 += xc[j] * xc[j+1];
            for (int j = 0; j < 62; j++) ac2 += xc[j] * xc[j+2];
            for (int j = 0; j < 61; j++) ac3 += xc[j] * xc[j+3];
            ac1 /= var_sum; ac2 /= var_sum; ac3 /= var_sum;
        }

        feat[0] = (float)mean; feat[1] = (float)std; feat[2] = (float)minv; feat[3] = (float)maxv;
        feat[4] = (float)(diff_sum / 63.0); feat[5] = (float)diff_max;
        feat[6] = (float)(diff2_sum / 62.0); feat[7] = (float)ac1; feat[8] = (float)ac2; feat[9] = (float)ac3;

        // normalize
        for (int f = 0; f < 10; f++) feat[f] = (feat[f] - f_mean[f]) / f_std[f];

        // MLP forward: 10 -> 16 ReLU -> 2
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int f = 0; f < 10; f++) acc += feat[f] * W1[f * 16 + h];
            hidden_act[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 16; h++) acc += hidden_act[h] * W2[h * 2 + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```