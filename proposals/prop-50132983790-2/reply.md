```hypothesis
A 1D CNN with 8 filters of kernel size 3 exploits translation invariance: spikes, level shifts, and frequency changes look similar at any position. Weight sharing drastically reduces parameters versus the position-wise linear baseline, so it should achieve higher dev accuracy with far fewer FLOPs. If dev accuracy does not exceed label-linear, the anomalies are not translation-invariant or the model is too shallow.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    input_len = card["input"]["bytes"]
    num_classes = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, input_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5
    X = X[:, :, np.newaxis]  # (n, input_len, 1)

    rng = np.random.default_rng(SEED)
    # He initialization
    conv_w = rng.normal(0, math.sqrt(2.0 / (KERNEL_SIZE * 1)), (KERNEL_SIZE, 1, NUM_FILTERS)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    linear_w = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, num_classes)).astype(np.float32)
    linear_b = np.zeros(num_classes, dtype=np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            bs = x.shape[0]

            # Forward
            x_pad = np.pad(x, ((0,0), (1,1), (0,0)), mode='constant')
            windows = np.zeros((bs, input_len, KERNEL_SIZE), dtype=np.float32)
            for i in range(input_len):
                windows[:, i, :] = x_pad[:, i:i+KERNEL_SIZE, 0]
            conv_out = np.einsum('bij,jk->bik', windows, conv_w[:,0,:]) + conv_b
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)
            logits = pool_out @ linear_w + linear_b

            # Loss & gradients
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(bs), yy] -= 1.0
            dlogits /= bs

            d_linear_w = pool_out.T @ dlogits + 2 * L2 * linear_w
            d_linear_b = dlogits.sum(axis=0)
            d_pool_out = dlogits @ linear_w.T
            d_relu_out = d_pool_out[:, np.newaxis, :] / input_len
            d_conv_out = d_relu_out * (conv_out > 0)
            d_conv_w = np.einsum('bij,bik->jk', windows, d_conv_out) + 2 * L2 * conv_w[:,0,:]
            d_conv_b = d_conv_out.sum(axis=(0,1))

            grads = [d_conv_w[:, np.newaxis, :], d_conv_b, d_linear_w, d_linear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, input_len, NUM_FILTERS, KERNEL_SIZE, num_classes)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int input_len = hd[1];
    int num_filters = hd[2];
    int kernel_size = hd[3];
    int num_classes = hd[4];
    if (num_classes < 1 || num_classes > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    size_t expected = 20 + (size_t)(kernel_size * num_filters + num_filters + num_filters * num_classes + num_classes) * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *data = (float *)(hd + 5);
    float *conv_w = data;
    float *conv_b = conv_w + kernel_size * num_filters;
    float *linear_w = conv_b + num_filters;
    float *linear_b = linear_w + num_filters * num_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input_f = malloc(input_len * sizeof(float));
    float *sum_pool = malloc(num_filters * sizeof(float));
    float *scores = malloc(num_classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != input_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, input_len); return 3; }

        for (int j = 0; j < input_len; j++)
            input_f[j] = (xi[j] - 127.5f) / 127.5f;

        for (int f = 0; f < num_filters; f++) sum_pool[f] = 0.0f;

        int radius = kernel_size / 2;
        for (int p = 0; p < input_len; p++) {
            for (int f = 0; f < num_filters; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = p - radius + kk;
                    if (idx >= 0 && idx < input_len)
                        acc += input_f[idx] * conv_w[kk * num_filters + f];
                }
                if (acc < 0.0f) acc = 0.0f;
                sum_pool[f] += acc;
            }
        }

        for (int f = 0; f < num_filters; f++) sum_pool[f] /= input_len;

        for (int c = 0; c < num_classes; c++) {
            float sc = linear_b[c];
            for (int f = 0; f < num_filters; f++)
                sc += sum_pool[f] * linear_w[f * num_classes + c];
            scores[c] = sc;
        }

        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(input_f); free(sum_pool); free(scores);
    if (x) free(x);
    return 0;
}
```