```hypothesis
Family: label-tinycnn. A tiny 1D CNN (16 filters, kernel 5) with global max+avg pooling and a linear head captures temporal anomaly patterns (spikes, level shifts, frequency changes) that per-position logistic regression misses. The model has ~1.5k parameters, so inference is ~10k FLOPs/item — far cheaper than the current frontier. If dev accuracy does not exceed label-linear (~0.9695), the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
NUM_FILTERS = 16
KERNEL_SIZE = 5
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS = 50
SEED = 1
MAGIC = 0x54434E31  # 'TCN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64

    # Dequantize: (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # Global normalization stats (computed on all training data)
    input_mean = X.mean()
    input_std = X.std() or 1.0
    X = (X - input_mean) / input_std  # (N, 64)

    rng = np.random.default_rng(SEED)

    # He initialization for conv weights (fan_in = KERNEL_SIZE)
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)

    # FC layer: 2*NUM_FILTERS (max+avg) -> C
    fc_w = (rng.normal(0, math.sqrt(2.0 / (2 * NUM_FILTERS)), (C, 2 * NUM_FILTERS))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    total_steps = EPOCHS * steps_per_epoch
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, 64)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # im2col: (B, 60, 5) -> (B*60, 5)
            patches = np.lib.stride_tricks.sliding_window_view(x, KERNEL_SIZE, axis=1)  # (B, 60, 5)
            patches_flat = patches.reshape(-1, KERNEL_SIZE)  # (B*60, 5)

            # Conv: (B*60, 5) @ (5, F) -> (B*60, F) + bias
            conv_out = patches_flat @ conv_w.T + conv_b  # (B*60, F)
            conv_out = np.maximum(conv_out, 0)  # ReLU
            conv_out = conv_out.reshape(B, 60, NUM_FILTERS)  # (B, 60, F)

            # Global max and avg pool over time (axis=1)
            max_pool = conv_out.max(axis=1)  # (B, F)
            avg_pool = conv_out.mean(axis=1)  # (B, F)
            feat = np.concatenate([max_pool, avg_pool], axis=1)  # (B, 2F)

            # FC
            logits = feat @ fc_w.T + fc_b  # (B, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # (B, C)

            # FC gradients
            grad_fc_w = grad_logits.T @ feat + L2 * fc_w  # (C, 2F)
            grad_fc_b = grad_logits.sum(axis=0)           # (C,)

            # Backprop to conv_out
            grad_feat = grad_logits @ fc_w  # (B, 2F)
            grad_max = grad_feat[:, :NUM_FILTERS]  # (B, F)
            grad_avg = grad_feat[:, NUM_FILTERS:]  # (B, F)

            # Max pool gradient: route to argmax positions
            grad_conv = np.zeros_like(conv_out)  # (B, 60, F)
            max_indices = conv_out.argmax(axis=1)  # (B, F)
            for f in range(NUM_FILTERS):
                grad_conv[np.arange(B), max_indices[:, f], f] += grad_max[:, f]

            # Avg pool gradient: distribute equally
            grad_conv += grad_avg[:, None, :] / 60.0

            # ReLU mask
            grad_conv *= (conv_out > 0)

            # Conv weight gradient: patches_flat.T @ grad_conv_flat
            grad_conv_flat = grad_conv.reshape(-1, NUM_FILTERS)  # (B*60, F)
            grad_conv_w = patches_flat.T @ grad_conv_flat + L2 * conv_w  # (5, F)
            grad_conv_b = grad_conv_flat.sum(axis=0)  # (F,)

            grads = [grad_conv_w.T, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Layout: magic, d, NUM_FILTERS, KERNEL_SIZE, C, input_mean, input_std,
    # conv_w[F][K], conv_b[F], fc_w[C][2F], fc_b[C]
    header = struct.pack("<6i2f", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, C, 0, 0)  # placeholder for mean/std
    # We'll write mean/std as floats after header
    out = bytearray()
    out += struct.pack("<6i2f", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, C, input_mean, input_std)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()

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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 28) { fprintf(stderr, "bad weights: too small\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54434E31) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1];
    int F = hd[2];
    int K = hd[3];
    int C = hd[4];
    float input_mean = ((float *)hd)[5];
    float input_std  = ((float *)hd)[6];

    if (d != 64 || F != 16 || K != 5 || C != 2) {
        fprintf(stderr, "bad weights: unexpected dimensions\n"); return 3;
    }

    size_t expected = 28 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)C * 2 * F * 4 + (size_t)C * 4;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wb + 28);
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_w   = ptr; ptr += C * 2 * F;
    const float *fc_b   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = (float *)malloc(60 * F * sizeof(float));
    float *max_pool = (float *)malloc(F * sizeof(float));
    float *avg_pool = (float *)malloc(F * sizeof(float));
    float *feat = (float *)malloc(2 * F * sizeof(float));
    float *scores = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize and normalize
        float xf[64];
        for (int j = 0; j < d; j++) {
            xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
            xf[j] = (xf[j] - input_mean) / input_std;
        }

        // Convolution (valid, stride 1): output length 60
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            float maxv = -1e30f, sumv = 0.0f;
            for (int t = 0; t < 60; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) acc += xf[t + kk] * w[kk];
                if (acc < 0) acc = 0; // ReLU
                conv_out[t * F + f] = acc;
                if (acc > maxv) maxv = acc;
                sumv += acc;
            }
            max_pool[f] = maxv;
            avg_pool[f] = sumv / 60.0f;
        }

        // Features: max then avg
        for (int f = 0; f < F; f++) feat[f] = max_pool[f];
        for (int f = 0; f < F; f++) feat[F + f] = avg_pool[f];

        // Linear
        for (int c = 0; c < C; c++) {
            float sc = fc_b[c];
            for (int j = 0; j < 2 * F; j++) sc += feat[j] * fc_w[c * (2 * F) + j];
            scores[c] = sc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(max_pool); free(avg_pool); free(feat); free(scores);
    if (x) free(x);
    free(wb);
    return 0;
}
```