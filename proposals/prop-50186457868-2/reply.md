```hypothesis
Family: label-tconv1 (1-layer temporal CNN with global max pooling). 
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small 1D convolution (8 filters, kernel 5) + ReLU + max-over-time captures them with ~66 params, far fewer than a linear model on expanded differences, and inference is ~2560 MACs/item. 
Failure signal: dev accuracy ≤ label-linear (i.e., no improvement over the linear baseline on this task).
```

```python
"""label-tconv1: 1D temporal CNN (1 conv layer, ReLU, global max pool, linear) for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: int32 magic 0x54434E31, d, C, OC, K; float32 mean[d], std[d], conv_w[OC][K], conv_b[OC], lin_w[OC][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
OC, K = 8, 5          # conv output channels, kernel size (odd)
PAD = K // 2          # padding to keep length d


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
    d, C = X_bytes.shape[1], card["classes"]
    assert d == 64 and C == 2 and K == 5 and OC == 8

    rng = np.random.default_rng(SEED)

    # per-position normalization (like label-linear)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mean) / std)[:, :, None]   # (n, d, 1)

    # parameters
    # conv: (OC, K)  -- applied per channel (1 input channel)
    conv_w = (rng.uniform(-1, 1, (OC, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(OC, np.float32)
    # linear: (OC, C)
    lin_w = (rng.uniform(-1, 1, (OC, C)) * math.sqrt(6.0 / OC)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, max(1, math.ceil(SAMPLES / n)))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]                 # (b, d, 1)
            yy = y[idx]                # (b,)

            # ----- forward -----
            # conv1d with zero padding, stride 1, output length d
            b = x.shape[0]
            # pad: (b, d + 2*pad, 1)
            xpad = np.pad(x, ((0, 0), (PAD, PAD), (0, 0)), mode='constant')
            # im2col: (b, d, K)
            cols = np.lib.stride_tricks.sliding_window_view(xpad[:, :, 0], K, axis=1)  # (b, d, K)
            # conv: (b, d, OC)
            conv_out = np.einsum('bdk,ok->bdo', cols, conv_w) + conv_b
            # ReLU
            h = np.maximum(conv_out, 0.0)
            # global max pool over time -> (b, OC)
            pooled = h.max(axis=1)
            # linear
            logits = pooled @ lin_w + lin_b          # (b, C)

            # ----- loss & grad (softmax CE) -----
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                  # (b, C)

            # lin grad
            grad_lin_w = pooled.T @ grad_logits      # (OC, C)
            grad_lin_b = grad_logits.sum(axis=0)     # (C,)
            grad_pooled = grad_logits @ lin_w.T      # (b, OC)

            # pool grad: route to max positions
            grad_h = np.zeros_like(h)
            max_pos = h.argmax(axis=1)               # (b, OC)
            for i in range(b):
                for c in range(OC):
                    grad_h[i, max_pos[i, c], c] = grad_pooled[i, c]

            # ReLU grad
            grad_conv = grad_h * (conv_out > 0)

            # conv grad
            grad_conv_w = np.einsum('bdo,bdk->ok', grad_conv, cols)   # (OC, K)
            grad_conv_b = grad_conv.sum(axis=(0, 1))                   # (OC,)

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # ----- Adam update -----
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8) + LR * L2 * p

    # ----- export weights -----
    # magic, d, C, OC, K
    header = struct.pack("<5i", 0x54434E31, d, C, OC, K)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tconv1 inference: ./infer weights.bin in.rec N
 * 1D conv (OC filters, kernel K, zero pad), ReLU, global max pool, linear -> 2 classes.
 * Weights format: int32 magic(0x54434E31), d, C, OC, K; float32 mean[d], std[d],
 *   conv_w[OC][K], conv_b[OC], lin_w[OC][C], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], OC = hd[3], K = hd[4];
    int PAD = K / 2;
    if (C != 2 || d != 64 || OC != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)(d + d + OC * K + OC + OC * C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)OC * K;
    const float *lin_w  = conv_b + OC;
    const float *lin_b  = lin_w  + (size_t)OC * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = (float *)malloc(d * sizeof(float));
    float *conv_out = (float *)malloc(d * OC * sizeof(float));
    float *pooled = (float *)malloc(OC * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with zero padding
        for (int oc = 0; oc < OC; oc++) {
            const float *w = conv_w + oc * K;
            float b = conv_b[oc];
            for (int t = 0; t < d; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) acc += xnorm[idx] * w[kk];
                }
                conv_out[t * OC + oc] = acc > 0.0f ? acc : 0.0f;  // ReLU fused
            }
        }

        // global max pool over time
        for (int oc = 0; oc < OC; oc++) {
            float mx = conv_out[oc];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * OC + oc];
                if (v > mx) mx = v;
            }
            pooled[oc] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int oc = 0; oc < OC; oc++) acc += pooled[oc] * lin_w[oc * C + c];
            logits[c] = acc;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xnorm); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```