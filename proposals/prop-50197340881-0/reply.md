```hypothesis
The anomaly task injects local temporal corruptions (spike, level shift, frequency change) into 64-sample sinusoids. A linear per-position model cannot capture the multi-sample signatures of these events. A tiny 1D CNN (kernel=3, 8 filters, ReLU, global max-pool, linear head) learns local anomaly detectors while adding only ~2k parameters. It should raise dev accuracy above the linear baseline at ~5k FLOPs/item. If dev accuracy does not improve, the anomalies are not locally detectable or the linear features already suffice.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(1->F, K=3, same pad) -> ReLU -> GlobalMaxPool -> Linear(F->C).
Exports: magic 0x434E4E31, d, K, F, C; norm_table[d][256] (float32); conv_w[F][K], conv_b[F]; lin_w[C][F], lin_b[C]."""
import json, math, struct, sys

import numpy as np

F = 8          # number of filters
K = 3          # kernel size (odd)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = K // 2   # same padding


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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    # build lookup table for inference
    norm_table = ((np.arange(256, dtype=np.float32)[:, None] - mu) / sd).T  # [d, 256]

    # normalized training data
    Xn = ((X.astype(np.float32) - mu) / sd)  # [n, d]

    # model parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # [b, d]
            yy = y[idx]          # [b]

            # im2col: [b, d, K]
            xpad = np.pad(x, ((0, 0), (PAD, PAD)), mode='constant')
            patches = np.lib.stride_tricks.sliding_window_view(xpad, K, axis=1)  # [b, d, K]

            # forward
            h = patches @ conv_w.T + conv_b          # [b, d, F]
            h = np.maximum(h, 0)                     # ReLU
            feat = h.max(axis=1)                     # [b, F] global max pool
            logits = feat @ lin_w.T + lin_b          # [b, C]

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = probs / len(yy)                      # [b, C]

            # backward
            grad_lin_w = g.T @ feat + L2 * lin_w
            grad_lin_b = g.sum(axis=0)
            g_feat = g @ lin_w                       # [b, F]
            g_h = g_feat[:, None, :] * (h > 0)       # [b, d, F]
            grad_conv_w = g_h.transpose(0, 2, 1).reshape(-1, F).T @ patches.reshape(-1, K) / n  # WRONG: need sum over batch and positions
            # Correct gradient for conv_w: sum over batch and positions of g_h[b, pos, f] * patches[b, pos, :]
            grad_conv_w = np.zeros_like(conv_w)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = np.sum(g_h[:, :, f] * patches[:, :, k])
            grad_conv_w += L2 * conv_w
            grad_conv_b = g_h.sum(axis=(0, 1))

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, K, F, C
    out = struct.pack("<5i", 0x434E4E31, d, K, F, C)
    out += norm_table.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    int PAD = K / 2;
    if (C < 1 || C > 256 || d != 64 || K != 3) { fprintf(stderr, "bad header\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 256 * sizeof(float)      // norm_table
        + (size_t)F * K * sizeof(float)        // conv_w
        + (size_t)F * sizeof(float)            // conv_b
        + (size_t)C * F * sizeof(float)        // lin_w
        + (size_t)C * sizeof(float);           // lin_b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *norm_table = ptr; ptr += d * 256;
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *lin_w = ptr; ptr += C * F;
    const float *lin_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *padded = malloc((d + 2 * PAD) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *feat = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize using lookup table
        for (int j = 0; j < d; j++) {
            padded[PAD + j] = norm_table[j * 256 + xi[j]];
        }
        // zero padding
        for (int j = 0; j < PAD; j++) padded[j] = 0.0f;
        for (int j = 0; j < PAD; j++) padded[d + PAD + j] = 0.0f;

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) acc += padded[t + kk] * w[kk];
                conv_out[t * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > m) m = v;
            }
            feat[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) acc += feat[f] * lin_w[c * F + f];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(padded); free(conv_out); free(feat); free(logits);
    if (x) free(x);
    return 0;
}
```