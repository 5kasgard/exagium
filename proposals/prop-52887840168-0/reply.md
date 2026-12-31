```hypothesis
Family: label-cnn1d (1D convolutional net with shared byte embeddings). The anomalies are local temporal patterns (spike, level shift, frequency change) in a 64-sample window; a small CNN with weight sharing across time should detect them better than a per-position linear model. We expect higher dev accuracy than label-linear at similar CPU cost (embedding + conv + pooling + linear ≈ 1.1k params, ~2k FLOPs/item). Failure: dev accuracy ≤ label-linear or inference > 2× label-linear cycles.
```

```python
"""label-cnn1d: 1D CNN with shared byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Architecture: byte embedding (256 x E) -> Conv1D (F filters, kernel K, ReLU) -> global max pool -> Linear (C=2).
Exported weights: magic 0x434E4E31, d, E, F, K, C; then float32 arrays in order:
  emb[256*E], conv_w[F*E*K], conv_b[F], fc_w[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

E = 4          # embedding dimension
F = 8          # number of conv filters
K = 3          # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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

    # parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def forward(xb):
        # xb: (B, d) uint8
        B = xb.shape[0]
        # embedding: (B, d, E)
        x_emb = emb[xb]                       # (B, d, E)
        # conv1d: valid, no padding -> (B, d-K+1, F)
        conv_out = np.zeros((B, d - K + 1, F), np.float32)
        for f in range(F):
            for kk in range(K):
                conv_out[:, :, f] += x_emb[:, kk:kk + d - K + 1] @ conv_w[f, :, kk]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool over time -> (B, F)
        pooled = conv_out.max(axis=1)
        # linear
        logits = pooled @ fc_w + fc_b
        return logits, pooled, conv_out, x_emb

    def loss_grad(logits, yb):
        # logits (B, C), yb (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        grad_logits = probs / B
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        return loss, grad_logits

    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, conv_out, x_emb = forward(xb)
            loss, g_logits = loss_grad(logits, yb)

            # gradients
            g_fc_w = pooled.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ fc_w.T                        # (B, F)

            # max pool gradient: route to max positions
            g_conv = np.zeros_like(conv_out)
            for b in range(xb.shape[0]):
                for f in range(F):
                    max_pos = conv_out[b, :, f].argmax()
                    g_conv[b, max_pos, f] = g_pooled[b, f]

            # ReLU gradient
            g_conv[conv_out <= 0] = 0

            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_conv.sum(axis=(0, 1))
            g_x_emb = np.zeros_like(x_emb)
            for f in range(F):
                for kk in range(K):
                    x_slice = x_emb[:, kk:kk + d - K + 1]      # (B, d-K+1, E)
                    g_conv_w[f, :, kk] = x_slice.transpose(0, 2, 1) @ g_conv[:, :, f] + L2 * conv_w[f, :, kk]
                    g_x_emb[:, kk:kk + d - K + 1] += g_conv[:, :, f][:, :, None] @ conv_w[f, :, kk][None, :]

            # embedding gradient (accumulate over positions)
            g_emb = np.zeros_like(emb)
            for b in range(xb.shape[0]):
                for pos in range(d):
                    g_emb[xb[b, pos]] += g_x_emb[b, pos]

            grads = [g_emb, g_conv_w, g_conv_b, g_fc_w, g_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<6i", magic, d, E, F, K, C)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weight format: magic 0x434E4E31, d, E, F, K, C (int32 each), then float32 arrays:
 *   emb[256*E], conv_w[F*E*K], conv_b[F], fc_w[F*C], fc_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E != 4 || F != 8 || K != 3) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    size_t expected = 24 + 4 * (256 * E + F * E * K + F + F * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // buffers
    float *x_emb = (float *)malloc(d * E * sizeof(float));
    float *conv_out = (float *)malloc((d - K + 1) * F * sizeof(float));
    float *pooled = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            for (int j = 0; j < E; j++) x_emb[t * E + j] = e[j];
        }

        // conv1d (valid)
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f * E * K;
            for (int t = 0; t < T; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *xe = x_emb + (t + kk) * E;
                    const float *wk = wf + kk * E;
                    for (int j = 0; j < E; j++) sum += xe[j] * wk[j];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < T; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```