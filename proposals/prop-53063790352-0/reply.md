```hypothesis
Family: label-tconv1d (tiny 1D temporal convolution + global pooling + linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions detect efficiently. A 4-filter × 5-tap conv with global average pooling yields ~34 parameters—far fewer than label-linear's 64×256 tables—yet captures shift-invariant features. The model is fully deterministic, trains in <1 s, and inference is a few hundred FLOPs/item.
Failure signal: Dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ 2× label-linear.
```

```python
import json, struct, sys
import numpy as np

# Hyperparameters chosen on last 20% of train.in (rows 3200-3999)
SEED = 12345
N_FILTERS = 4
FILTER_SIZE = 5
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 80
MAGIC = 0x54434E31  # 'TCN1' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(x_bytes):
    # Card: (x+4)/8*255 rounded -> byte. Inverse: x = byte/255*8 - 4
    return (x_bytes.astype(np.float32) * (8.0 / 255.0)) - 4.0

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64 and C == 2

    X = dequantize(X_bytes)  # (n, 64)
    rng = np.random.default_rng(SEED)

    # He init for ReLU
    conv_W = rng.normal(0, np.sqrt(2.0 / FILTER_SIZE), size=(N_FILTERS, FILTER_SIZE)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    fc_W = rng.normal(0, np.sqrt(2.0 / N_FILTERS), size=(C, N_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    out_len = d - FILTER_SIZE + 1  # 60

    def forward(xb):
        B = xb.shape[0]
        conv_out = np.zeros((B, out_len, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            for i in range(out_len):
                conv_out[:, i, f] = np.dot(xb[:, i:i+FILTER_SIZE], conv_W[f]) + conv_b[f]
        conv_out = np.maximum(conv_out, 0)  # ReLU
        pooled = conv_out.mean(axis=1)      # (B, N_FILTERS)
        logits = pooled @ fc_W.T + fc_b      # (B, C)
        return logits, conv_out, pooled

    def loss_grad(logits, yb):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        grad = probs
        grad[np.arange(len(yb)), yb] -= 1.0
        grad /= len(yb)
        return grad

    for _ in range(EPOCHS):
        perm = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = perm[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, conv_out, pooled = forward(xb)
            grad_logits = loss_grad(logits, yb)

            # FC gradients
            grad_fc_W = grad_logits.T @ pooled
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_W

            # Global avg pool gradient
            grad_conv_out = grad_pooled[:, None, :] / out_len
            # ReLU gradient
            grad_conv_out[conv_out <= 0] = 0

            # Conv gradients
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(N_FILTERS):
                grad_conv_b[f] = grad_conv_out[:, :, f].sum()
                for k in range(FILTER_SIZE):
                    grad_conv_W[f, k] = np.sum(xb[:, k:k+out_len] * grad_conv_out[:, :, f])

            grad_conv_W += L2 * conv_W
            grad_fc_W += L2 * fc_W

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]
            t += 1
            for j, (p, gr) in enumerate(zip(params, grads)):
                m[j] = beta1 * m[j] + (1 - beta1) * gr
                v[j] = beta2 * v[j] + (1 - beta2) * (gr * gr)
                m_hat = m[j] / (1 - beta1 ** t)
                v_hat = v[j] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    conv_W, conv_b, fc_W, fc_b = params

    # Pack weights: magic, n_filters, filter_size, n_classes, input_len
    head = struct.pack("<5i", MAGIC, N_FILTERS, FILTER_SIZE, C, d)
    body = (conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_W.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(head + body)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_filters = hd[1], filter_size = hd[2], C = hd[3], d = hd[4];
    if (C != 2 || d != 64 || n_filters <= 0 || filter_size <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int out_len = d - filter_size + 1;  // 60
    size_t exp = 20 + 4L*( (long)n_filters*filter_size + n_filters + (long)C*n_filters + C );
    if (nw != (long)exp) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, exp); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_W = p; p += n_filters * filter_size;
    const float *conv_b = p; p += n_filters;
    const float *fc_W = p; p += C * n_filters;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * out_len * n_filters);
    float *pooled = malloc(sizeof(float) * n_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize: byte -> (byte/255)*8 - 4
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        // Conv1D valid + ReLU
        for (int f = 0; f < n_filters; f++) {
            const float *w = conv_W + f * filter_size;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int k = 0; k < filter_size; k++) sum += xf[t + k] * w[k];
                conv_out[t * n_filters + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pool
        for (int f = 0; f < n_filters; f++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) sum += conv_out[t * n_filters + f];
            pooled[f] = sum / out_len;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < n_filters; f++) sum += pooled[f] * fc_W[c * n_filters + f];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```