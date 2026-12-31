```hypothesis
Family: label-conv1d. A tiny 1D CNN (kernel 3, 16 filters, global max-pool, linear) captures local temporal anomalies (spikes, frequency shifts) that per-byte linear models miss. With ~500 parameters it adds negligible CPU cost. If dev accuracy doesn't beat label-linear, the anomalies aren't local or the model is too small.
```
```python
"""label-conv1d: tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, struct, sys, math

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
KERNEL = 3
FILTERS = 16
MAGIC = 0x434F4E56  # 'CONV'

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
    N, D = X_bytes.shape
    assert D == 64

    # Normalize: (x - 127.5) / 127.5 -> [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (N, 64)
    X = X[:, :, None]  # (N, 64, 1)

    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # He initialization for conv
    fan_in = KERNEL * 1
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), (KERNEL, 1, FILTERS)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # Xavier for fc
    fc_w = rng.normal(0, math.sqrt(2.0 / (FILTERS + C)), (FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    # Adam state
    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(x, train=True):
        # x: (B, 64, 1)
        B = x.shape[0]
        # conv1d with padding=1
        x_pad = np.pad(x, ((0,0), (1,1), (0,0)), mode='constant')
        cols = np.lib.stride_tricks.sliding_window_view(x_pad, (KERNEL, 1), axis=(1,2)).squeeze(-1)  # (B, 64, KERNEL)
        conv_out = np.einsum('bki,kif->bkf', cols, conv_w) + conv_b
        relu_out = np.maximum(conv_out, 0)
        pooled = np.max(relu_out, axis=1)  # (B, FILTERS)
        logits = pooled @ fc_w + fc_b  # (B, C)
        return logits, relu_out, pooled

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, relu_out, pooled = forward(xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            # Backprop
            dfc_w = pooled.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpooled = dlogits @ fc_w.T  # (B, FILTERS)
            drelu = np.zeros_like(relu_out)
            max_idx = np.argmax(relu_out, axis=1)  # (B, FILTERS)
            for b in range(B):
                for f in range(FILTERS):
                    drelu[b, max_idx[b, f], f] = dpooled[b, f]
            dconv = drelu * (conv_out > 0)  # (B, 64, FILTERS)
            dconv_w = np.einsum('bki,bkf->kif', cols, dconv) + L2 * conv_w
            dconv_b = dconv.sum(axis=(0,1))
            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    header = struct.pack("<5i", MAGIC, D, KERNEL, FILTERS, C)
    conv_w_flat = conv_w.reshape(-1).astype("<f4")
    conv_b_flat = conv_b.astype("<f4")
    fc_w_flat = fc_w.reshape(-1).astype("<f4")
    fc_b_flat = fc_b.astype("<f4")
    out = header + conv_w_flat.tobytes() + conv_b_flat.tobytes() + fc_w_flat.tobytes() + fc_b_flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN: kernel 3, 16 filters, global max pool, linear to 2 classes.
 * Weights format: magic(0x434F4E56), d, kernel, filters, C; then conv_w[kernel*filters], conv_b[filters], fc_w[filters*C], fc_b[C] all float32 LE. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], kernel = hd[2], filters = hd[3], C = hd[4];
    if (d != 64 || kernel != 3 || filters != 16 || C != 2) {
        fprintf(stderr, "unexpected weights dims\n"); return 3;
    }
    size_t expected = 20 + (size_t)kernel * filters * 4 + (size_t)filters * 4 + (size_t)filters * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *conv_w = (float *)(wb + 20);
    float *conv_b = conv_w + kernel * filters;
    float *fc_w = conv_b + filters;
    float *fc_b = fc_w + filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(64 * filters * sizeof(float));
    float *relu_out = malloc(64 * filters * sizeof(float));
    float *pooled = malloc(filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float in[64];
        for (int j = 0; j < d; j++) {
            in[j] = (xi[j] - 127.5f) / 127.5f;
        }

        for (int t = 0; t < 64; t++) {
            for (int f = 0; f < filters; f++) {
                float sum = conv_b[f];
                for (int ki = 0; ki < kernel; ki++) {
                    int idx = t + ki - 1;
                    float val = (idx >= 0 && idx < 64) ? in[idx] : 0.0f;
                    sum += val * conv_w[ki * filters + f];
                }
                conv_out[t * filters + f] = sum;
                relu_out[t * filters + f] = sum > 0 ? sum : 0;
            }
        }

        for (int f = 0; f < filters; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < 64; t++) {
                float v = relu_out[t * filters + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < filters; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = c;
        }
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(relu_out);
    free(pooled);
    free(logits);
    free(wb);
    if (x) free(x);
    return 0;
}
```