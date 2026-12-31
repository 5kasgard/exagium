```hypothesis
Family: anomlp (anomaly MLP). Anomalies (spikes, level shifts, frequency changes) manifest strongly in first and second differences of the quantized sinusoid. A 1-hidden-layer MLP on raw bytes + 1st/2nd differences (189 features) captures these non-linear interactions better than linear models, while remaining faster than CNNs. Fixed hyperparameters (H=32, Adam 3e-3) avoid tuning. If dev accuracy ≤0.9695 (label-linear) or instructions >80k, the hypothesis fails.
```
```python
"""anomlp: MLP on raw + 1st/2nd differences for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape

    # Features: raw (64) + 1st diff (63) + 2nd diff (62) = 189
    f_raw = X.astype(np.float32)
    f_d1 = (X[:, 1:] - X[:, :-1]).astype(np.float32)
    f_d2 = (f_d1[:, 1:] - f_d1[:, :-1]).astype(np.float32)
    feats = np.hstack([f_raw, f_d1, f_d2])
    nf = feats.shape[1]

    # Normalize per feature
    mean = feats.mean(axis=0).astype(np.float32)
    std = feats.std(axis=0).astype(np.float32)
    std[std < 1e-8] = 1.0
    Z = ((feats - mean) / std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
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
            a = z @ W1 + b1
            h = np.maximum(a, 0, dtype=np.float32)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh *= (a > 0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Header: magic, nf, H, C
    # Then: mean[nf], std[nf], W1[nf*H], b1[H], W2[H*C], b2[C] all float32 little-endian
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anomlp inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Features: raw(64) + diff1(63) + diff2(62) = 189.
 * MLP: 189 -> ReLU(32) -> Linear(2). Weights from train.py. */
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
    int nf = hd[1], H = hd[2], C = hd[3];
    if (nf != 189 || H != 32 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4 * (nf * 2 + (size_t)nf * H + H + (size_t)H * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + nf;
    const float *W1   = std + nf;
    const float *b1   = W1 + (size_t)nf * H;
    const float *W2   = b1 + H;
    const float *b2   = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[189];
    float hidden[32];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // raw features (0..63)
        for (int j = 0; j < 64; j++) {
            feats[j] = ((float)xi[j] - mean[j]) / std[j];
        }
        // 1st differences (64..126)
        for (int j = 0; j < 63; j++) {
            float d1 = (float)xi[j+1] - (float)xi[j];
            feats[64 + j] = (d1 - mean[64 + j]) / std[64 + j];
        }
        // 2nd differences (127..188)
        for (int j = 0; j < 62; j++) {
            float d2 = (float)xi[j+2] - 2.0f * (float)xi[j+1] + (float)xi[j];
            feats[127 + j] = (d2 - mean[127 + j]) / std[127 + j];
        }

        // Hidden layer: ReLU(feats @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < nf; f++) acc += feats[f] * W1[(size_t)f * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        // Output layer: hidden @ W2 + b2
        logits[0] = b2[0]; logits[1] = b2[1];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            logits[0] += hv * W2[(size_t)h * C + 0];
            logits[1] += hv * W2[(size_t)h * C + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```