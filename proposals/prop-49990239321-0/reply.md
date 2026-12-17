```hypothesis
Anomalies in quantized sinusoids (spikes, level shifts, frequency changes) create distinctive temporal signatures—sharp derivatives, curvature changes, spectral perturbations—that per-sample linear models cannot capture. A shallow MLP on raw samples plus first/second differences (189 features total) explicitly represents these local dynamics. With 32 ReLU units it adds ~6k FLOPs/item (still <1 µs) and should lift dev accuracy above label-linear; if dev accuracy does not improve by ≥0.5 pp the family is not justified.
```
```python
"""label-temporal: MLP on raw bytes + 1st/2nd differences for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Exports: magic, d_orig, H, C, n_feat; float32 mean[n_feat], std[n_feat], W1[n_feat,H], b1[H], W2[H,C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D31  # "TEM1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_features(X):
    """X: (n, 64) uint8 -> (n, 189) float32: raw, diff1, diff2"""
    n, d = X.shape
    assert d == 64
    Xf = X.astype(np.float32)
    feats = np.empty((n, 189), dtype=np.float32)
    feats[:, :64] = Xf
    feats[:, 64:127] = Xf[:, 1:] - Xf[:, :63]          # 63 first differences
    feats[:, 127:] = Xf[:, 2:] - 2*Xf[:, 1:63] + Xf[:, :62]  # 62 second differences
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = build_features(X)                    # (n, 189)
    n, k = Z.shape
    assert k == 189

    # per-feature z-score
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = (g @ W2.T) * (a > 0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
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

    # pack weights
    out = struct.pack("<5i", MAGIC, 64, H, C, k)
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
/* label-temporal inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Features: raw[64] + diff1[63] + diff2[62] = 189.
 * MLP: 189 -> 32 ReLU -> 2 linear. Output: argmax class (0/1). */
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
    if (nw < 20 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d_orig = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d_orig != 64 || C != 2 || K != 189 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t expected = 20 + (size_t)K * 4 * 2 + (size_t)K * H * 4 + H * 4 + (size_t)H * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + K;
    const float *W1 = sd + K;
    const float *b1 = W1 + (size_t)K * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(K * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // raw features 0..63
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // first differences 64..126
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)xi[j + 1] - (float)xi[j];
        // second differences 127..188
        for (int j = 0; j < 62; j++) feat[127 + j] = (float)xi[j + 2] - 2.0f * (float)xi[j + 1] + (float)xi[j];

        // normalize
        for (int j = 0; j < K; j++) feat[j] = (feat[j] - mu[j]) / sd[j];

        // hidden layer: ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < K; j++) sum += feat[j] * W1[(size_t)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }
        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```