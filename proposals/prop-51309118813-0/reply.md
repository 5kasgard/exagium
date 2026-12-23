```hypothesis
Family: label-conv1d. A 1D convolutional network with 8 filters of width 5, ReLU, global max pooling, and a linear output layer. Input bytes are per-position z-scored. This captures local anomalies (spikes, level shifts) better than a linear model. If dev accuracy does not exceed label-linear by >1%, the convolutional inductive bias is insufficient for this task.
```

```python
import json, math, struct, sys
import numpy as np

F = 8          # number of filters
K = 5          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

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
    d = X.shape[1]
    assert d == 64
    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std

    # Initialize parameters
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    L = d - K + 1

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]
            yy = y[idx]
            b = x.shape[0]

            # Forward
            conv_out = np.zeros((b, F, L), np.float32)
            for f in range(F):
                for i in range(L):
                    conv_out[:, f, i] = conv_b[f] + np.dot(x[:, i:i+K], conv_w[f])
            relu = np.maximum(conv_out, 0)
            pooled = relu.max(axis=2)
            logits = pooled @ fc_w + fc_b

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b

            # Backward fc
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T

            # Backward pooling (max)
            grad_relu = np.zeros_like(relu)
            for i in range(b):
                for f in range(F):
                    max_pos = np.argmax(relu[i, f])
                    grad_relu[i, f, max_pos] = grad_pooled[i, f]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_conv[:, f].sum()
                for i in range(L):
                    grad_conv_w[f] += x[:, i:i+K].T @ grad_conv[:, f, i]
            grad_conv_w += L2 * conv_w

            # Adam update
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (mean.astype('<f4').tobytes() + std.astype('<f4').tobytes() +
            conv_w.astype('<f4').tobytes() + conv_b.astype('<f4').tobytes() +
            fc_w.astype('<f4').tobytes() + fc_b.astype('<f4').tobytes())
    open(sys.argv[4], "wb").write(header + body)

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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected_floats = 2L*d + (long)F*K + F + (long)F*C + C;
    long expected_bytes = 20 + 4 * expected_floats;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    int L = d - K + 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float norm[64];
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int i_pos = 0; i_pos < L; i_pos++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[i_pos + kk] * conv_w[f * K + kk];
                }
                if (sum > max_val) max_val = sum;
            }
            features[f] = max_val > 0.0f ? max_val : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += features[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```