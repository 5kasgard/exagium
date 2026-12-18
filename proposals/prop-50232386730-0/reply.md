```hypothesis
Family: label-conv1d (tiny 1D CNN with global pooling). The anomaly windows are 64-sample quantized sinusoids where 10% have a localized spike, level shift, or frequency change. A linear per-byte model cannot exploit temporal locality; a few width-5 filters capture spikes and edges, while global max/avg pooling summarizes the whole window into 8 features. A linear head on these features adds negligible cost. If dev accuracy does not exceed label-linear by >0.5%, the family is not justified.
```
```python
"""label-conv1d: tiny 1D CNN (4 filters, width 5) + global max/avg pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
N_FILTERS, KERNEL_W = 4, 5
N_FEATS = N_FILTERS * 2  # max + avg per filter
CLASSES = 2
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
    d = card["input"]["bytes"]
    assert d == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Fixed normalization: bytes 0..255 map to approx [-1, 1]
    Xf = (X.astype(np.float32) - 127.5f) / 127.5f  # (n, 64)

    rng = np.random.default_rng(SEED)
    # Parameters
    conv_W = rng.uniform(-1, 1, (N_FILTERS, KERNEL_W)).astype(np.float32) * math.sqrt(6.0 / KERNEL_W)
    conv_b = np.zeros(N_FILTERS, np.float32)
    fc_W = rng.uniform(-1, 1, (N_FEATS, CLASSES)).astype(np.float32) * math.sqrt(6.0 / N_FEATS)
    fc_b = np.zeros(CLASSES, np.float32)
    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]          # (b, 64)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # Forward
            # conv: (b, 4, 60)
            conv_out = np.zeros((b, N_FILTERS, d - KERNEL_W + 1), np.float32)
            for f in range(N_FILTERS):
                for k in range(KERNEL_W):
                    conv_out[:, f, :] += conv_W[f, k] * x[:, k:k + conv_out.shape[2]]
            conv_out += conv_b.reshape(1, N_FILTERS, 1)
            relu = np.maximum(conv_out, 0.0)
            max_pool = relu.max(axis=2)           # (b, 4)
            avg_pool = relu.mean(axis=2)          # (b, 4)
            feats = np.concatenate([max_pool, avg_pool], axis=1)  # (b, 8)
            logits = feats @ fc_W + fc_b          # (b, 2)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            probs /= b  # (b, 2)

            # Backprop
            # fc grads
            grad_fc_W = feats.T @ probs + L2 * fc_W
            grad_fc_b = probs.sum(axis=0)

            # feat grads
            grad_feats = probs @ fc_W.T  # (b, 8)
            grad_max = grad_feats[:, :N_FILTERS]
            grad_avg = grad_feats[:, N_FILTERS:]

            # pool grads
            grad_relu = np.zeros_like(relu)
            # max pool: gradient to argmax positions
            for f in range(N_FILTERS):
                argmax_t = relu[:, f, :].argmax(axis=1)
                grad_relu[np.arange(b), f, argmax_t] += grad_max[:, f]
            # avg pool: gradient distributed equally
            grad_relu += (grad_avg[:, :, None] / relu.shape[2])

            # ReLU grad
            grad_conv = grad_relu * (conv_out > 0)

            # conv grads
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = grad_conv.sum(axis=(0, 2))
            for f in range(N_FILTERS):
                for k in range(KERNEL_W):
                    grad_conv_W[f, k] = (grad_conv[:, f, :] * x[:, k:k + grad_conv.shape[2]]).sum()
            grad_conv_W += L2 * conv_W

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, n_filters, kernel_w, classes; then floats
    # Order: conv_W[4][5], conv_b[4], fc_W[8][2], fc_b[2]
    flat = np.concatenate([
        conv_W.ravel(),
        conv_b.ravel(),
        fc_W.ravel(),
        fc_b.ravel()
    ]).astype('<f4')
    expected_floats = N_FILTERS * KERNEL_W + N_FILTERS + N_FEATS * CLASSES + CLASSES
    assert flat.shape[0] == expected_floats
    out = struct.pack("<5i", MAGIC, d, N_FILTERS, KERNEL_W, CLASSES) + flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 4 filters, width 5, ReLU, global max+avg pool, linear 8->2. */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel_w = hd[3], C = hd[4];
    if (d != 64 || n_filters != 4 || kernel_w != 5 || C != 2) {
        fprintf(stderr, "unexpected architecture params\n"); return 3;
    }
    int n_feats = n_filters * 2;
    long expected_floats = (long)n_filters * kernel_w + n_filters + (long)n_feats * C + C;
    long expected_bytes = 20 + (long)expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_W = p; p += n_filters * kernel_w;
    const float *conv_b = p; p += n_filters;
    const float *fc_W = p; p += n_feats * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[4][60];
    float feats[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1, 1]
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + ReLU
        int out_len = d - kernel_w + 1; // 60
        for (int f = 0; f < n_filters; f++) {
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_w; kk++) {
                    sum += conv_W[f * kernel_w + kk] * in_f[t + kk];
                }
                conv_out[f][t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max and avg pooling
        for (int f = 0; f < n_filters; f++) {
            float mx = conv_out[f][0];
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_out[f][t];
                if (v > mx) mx = v;
                sum += v;
            }
            feats[f] = mx;
            feats[n_filters + f] = sum / out_len;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int j = 0; j < n_feats; j++) s += feats[j] * fc_W[j * C + c];
            scores[c] = s;
        }

        // Argmax (first max wins)
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```