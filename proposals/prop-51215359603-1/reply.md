```hypothesis
Family: label-tcn8 (tiny 1D temporal conv net). The anomaly patterns (spike, level shift, frequency change) are local temporal distortions; a 1D conv with 8 filters of kernel 3 can learn these motifs, then global average pooling gives a translation-invariant 8-d feature vector for a final linear layer. This adds only ~1.5k multiply-adds per item (vs ~16k for label-linear's full 64*256 table) while capturing temporal structure. If dev accuracy does not exceed label-linear by >0.5%, the family is not justified.
```

```python
"""label-tcn8: 1D conv (8 filters, kernel 3) + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format (little-endian):
  magic 0x54434E31 (TCN1), d=64, F=8, K=3, C=2
  mean[d] float32, std[d] float32
  conv_w[F][K] float32, conv_b[F] float32
  fc_w[F][C] float32, fc_b[C] float32
"""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K, C = 8, 3, 2  # filters, kernel, classes


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # init conv
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # init fc
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(z):  # z: (B, d)
        # conv1d valid, kernel K, F filters
        B = z.shape[0]
        out_len = d - K + 1
        h = np.zeros((B, F, out_len), np.float32)
        for f in range(F):
            for k in range(K):
                h[:, f, :] += z[:, k:k + out_len] * conv_w[f, k]
            h[:, f, :] += conv_b[f]
        h = np.maximum(h, 0)  # ReLU
        # global avg pool
        feat = h.mean(axis=2)  # (B, F)
        # fc
        logits = feat @ fc_w + fc_b  # (B, C)
        return logits, feat, h

    def backward(feat, h, g_logits):  # g_logits: (B, C)
        B = g_logits.shape[0]
        g_fc_w = feat.T @ g_logits + L2 * fc_w
        g_fc_b = g_logits.sum(axis=0)
        g_feat = g_logits @ fc_w.T  # (B, F)
        g_h = np.zeros_like(h)
        for f in range(F):
            g_h[:, f, :] = g_feat[:, f:f+1] / (d - K + 1) * (h[:, f, :] > 0)
        g_conv_w = np.zeros_like(conv_w)
        g_conv_b = g_h.sum(axis=(0, 2))
        for f in range(F):
            for k in range(K):
                g_conv_w[f, k] = (g_h[:, f, :] * Xn[:, k:k + d - K + 1]).sum() + L2 * conv_w[f, k]
        return [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Xn[idx], y[idx]
            logits, feat, h = forward(z)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g_logits = (probs / len(yy)).astype(np.float32)
            grads = backward(feat, h, g_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    conv_w, conv_b, fc_w, fc_b = params
    out = struct.pack("<5i", 0x54434E31, d, F, K, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tcn8 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float zn[64];
    float h[8][62];   // F x (d-K+1)
    float feat[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) zn[j] = (xi[j] - mu[j]) / sd[j];
        // conv1d valid
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < out_len; t++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) acc += zn[t + kk] * conv_w[f * K + kk];
                h[f][t] = acc > 0 ? acc : 0; // ReLU
            }
        }
        // global avg pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) sum += h[f][t];
            feat[f] = sum / out_len;
        }
        // fc
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += feat[f] * fc_w[f * C + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```