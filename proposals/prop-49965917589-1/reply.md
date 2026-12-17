```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). Anomalies are local patterns (spike, level shift, frequency change) that are translation-invariant in the 64-sample window; a small convolutional layer can detect them better than a linear model. If dev accuracy does not exceed label-linear by at least 1% or inference cost per item exceeds 2x label-linear, the family is not justified.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
K = 8          # number of filters
L = 5          # kernel size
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
    C = card["classes"]
    d = X.shape[1]          # 64
    n = X.shape[0]

    # Per-position normalization (using training data only)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    rng = np.random.default_rng(SEED)
    # Parameters
    conv_W = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_W = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pool_len = d - L + 1  # 60

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx].astype(np.float32)   # (b, d)
            yy = y[idx]
            bsz = len(yy)

            # Forward
            # Convolution: (b, K, pool_len)
            conv_out = np.zeros((bsz, K, pool_len), np.float32)
            for k in range(K):
                for p in range(pool_len):
                    conv_out[:, k, p] = np.dot(x[:, p:p+L], conv_W[k]) + conv_b[k]
            relu = np.maximum(conv_out, 0)
            pool = relu.max(axis=2)          # (b, K)
            logits = pool @ fc_W.T + fc_b    # (b, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = probs / bsz        # (b, C)

            # Backprop
            grad_fc_W = grad_logits.T @ pool + L2 * fc_W
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_W   # (b, K)

            grad_relu = np.zeros_like(relu)
            for i in range(bsz):
                for k in range(K):
                    max_pos = np.argmax(relu[i, k])
                    grad_relu[i, k, max_pos] = grad_pool[i, k]

            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                for p in range(pool_len):
                    grad_conv_W[k] += (grad_relu[:, k, p][:, None] * x[:, p:p+L]).sum(axis=0)
                    grad_conv_b[k] += grad_relu[:, k, p].sum()
            grad_conv_W += L2 * conv_W

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, K, L, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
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
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    int pool_len = d - L + 1;
    long expected = 20L + 4L * (d + d + K * L + K + C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + K * L;
    const float *fc_W = conv_b + K;
    const float *fc_b = fc_W + C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(K * pool_len * sizeof(float));
    float *pool = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU + max pooling per filter
        for (int f = 0; f < K; f++) {
            float max_val = -1e30f;
            for (int p = 0; p < pool_len; p++) {
                float sum = conv_b[f];
                for (int l = 0; l < L; l++) {
                    sum += xn[p + l] * conv_W[f * L + l];
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > max_val) max_val = relu;
            }
            pool[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < K; f++) {
                sum += pool[f] * fc_W[c * K + f];
            }
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(pool); free(scores);
    if (x) free(x);
    return 0;
}
```