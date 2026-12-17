```hypothesis
Family: label-conv1d – a shallow 1D CNN (16 filters, kernel 5, ReLU, global max-pool, linear head).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that convolutions capture better than per-byte linear models.
Failure signal: Dev accuracy does not exceed label-linear by ≥1% or inference cost per item more than doubles.
```
```python
import json, math, struct, sys
import numpy as np

NUM_FILTERS = 16
KERNEL_SIZE = 5
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SEED = 1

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
    d = card["input"]["bytes"]
    assert d == 64
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    X_f = X.astype(np.float32)
    mean = X_f.mean(axis=0)
    std = X_f.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_f - mean) / std

    conv_W = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    linear_W = rng.normal(0, math.sqrt(2.0 / (NUM_FILTERS + C)), size=(C, NUM_FILTERS)).astype(np.float32)
    linear_b = np.zeros(C, dtype=np.float32)

    params = [conv_W, conv_b, linear_W, linear_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    conv_out_len = d - KERNEL_SIZE + 1

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]
            yy = y[idx]
            B = x.shape[0]

            conv_out = np.zeros((B, NUM_FILTERS, conv_out_len), dtype=np.float32)
            for f in range(NUM_FILTERS):
                w = conv_W[f]
                b = conv_b[f]
                for t_pos in range(conv_out_len):
                    conv_out[:, f, t_pos] = np.dot(x[:, t_pos:t_pos+KERNEL_SIZE], w) + b
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=2)
            scores = pooled @ linear_W.T + linear_b

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            grad_scores = probs.copy()
            grad_scores[np.arange(B), yy] -= 1.0
            grad_scores /= B

            grad_linear_W = grad_scores.T @ pooled + 2 * L2 * linear_W
            grad_linear_b = grad_scores.sum(axis=0)
            grad_pooled = grad_scores @ linear_W

            argmax = relu_out.argmax(axis=2)
            grad_relu = np.zeros_like(relu_out)
            for b_idx in range(B):
                for f_idx in range(NUM_FILTERS):
                    grad_relu[b_idx, f_idx, argmax[b_idx, f_idx]] = grad_pooled[b_idx, f_idx]

            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for f_idx in range(NUM_FILTERS):
                grad_conv_b[f_idx] = grad_conv[:, f_idx, :].sum()
                for t_pos in range(conv_out_len):
                    grad_conv_W[f_idx] += np.dot(grad_conv[:, f_idx, t_pos], x[:, t_pos:t_pos+KERNEL_SIZE])
            grad_conv_W += 2 * L2 * conv_W

            grads = [grad_conv_W, grad_conv_b, grad_linear_W, grad_linear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x434F4E56
    version = 1
    out = struct.pack("<6i", magic, version, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_W.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int version = hd[1];
    int d = hd[2];
    int num_filters = hd[3];
    int kernel_size = hd[4];
    int C = hd[5];
    if (d != 64 || C != 2 || num_filters != 16 || kernel_size != 5) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 24 + 4L * (d + d + num_filters * kernel_size + num_filters + C * num_filters + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(wb + 24);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *conv_W = ptr; ptr += num_filters * kernel_size;
    const float *conv_b = ptr; ptr += num_filters;
    const float *linear_W = ptr; ptr += C * num_filters;
    const float *linear_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    int conv_out_len = d - kernel_size + 1;
    float *conv_out = malloc(num_filters * conv_out_len * sizeof(float));
    float *pooled = malloc(num_filters * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float normed[64];
        for (int j = 0; j < d; j++) {
            normed[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int f = 0; f < num_filters; f++) {
            const float *w = conv_W + f * kernel_size;
            float b = conv_b[f];
            float max_val = -1e30f;
            for (int t = 0; t < conv_out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += normed[t + kk] * w[kk];
                }
                float relu = sum > 0 ? sum : 0;
                conv_out[f * conv_out_len + t] = relu;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            const float *w = linear_W + c * num_filters;
            for (int f = 0; f < num_filters; f++) {
                sum += pooled[f] * w[f];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(pooled);
    free(scores);
    free(wb);
    if (x) free(x);
    return 0;
}
```