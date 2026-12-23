```hypothesis
Family: label-conv1d. A shallow 1D CNN (8 filters, kernel 5, ReLU, global max-pool, linear) captures local temporal patterns (spikes, level shifts, frequency changes) that per-byte linear models miss. With ~66 parameters it stays tiny and fast. If dev accuracy does not exceed label-linear, or inference cost exceeds ~5000 instructions/item, the approach fails.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
N_FILTERS = 8
KERNEL_SIZE = 5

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
    d = card["input"]["bytes"]
    assert d == 64
    n = X_bytes.shape[0]

    # Convert bytes to float in [-4,4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # Normalize per position
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    X_norm = (X - mean) / std

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    scale_conv = math.sqrt(6.0 / (KERNEL_SIZE + N_FILTERS))
    W_conv = rng.uniform(-scale_conv, scale_conv, (N_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    scale_lin = math.sqrt(6.0 / (N_FILTERS + C))
    W_lin = rng.uniform(-scale_lin, scale_lin, (N_FILTERS, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            # im2col using sliding window view
            im2col = np.lib.stride_tricks.sliding_window_view(x_batch, KERNEL_SIZE, axis=1)
            im2col = im2col.reshape(-1, KERNEL_SIZE)  # (B*60, 5)

            # Forward conv
            conv_out = im2col @ W_conv.T + b_conv        # (B*60, N_FILTERS)
            relu_out = np.maximum(conv_out, 0)
            relu_out = relu_out.reshape(B, -1, N_FILTERS)  # (B, 60, N_FILTERS)
            max_vals = relu_out.max(axis=1)               # (B, N_FILTERS)
            max_pos = relu_out.argmax(axis=1)             # (B, N_FILTERS)

            # Linear
            scores = max_vals @ W_lin + b_lin             # (B, C)
            scores_max = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            grad_scores = probs
            grad_scores[np.arange(B), y_batch] -= 1.0
            grad_scores /= B

            grad_W_lin = max_vals.T @ grad_scores + L2 * W_lin
            grad_b_lin = grad_scores.sum(axis=0)
            grad_max_vals = grad_scores @ W_lin.T         # (B, N_FILTERS)

            grad_relu = np.zeros_like(relu_out)
            for i in range(B):
                for f in range(N_FILTERS):
                    grad_relu[i, max_pos[i, f], f] = grad_max_vals[i, f]

            grad_conv = grad_relu * (conv_out.reshape(B, 60, N_FILTERS) > 0)
            grad_conv_flat = grad_conv.reshape(-1, N_FILTERS)  # (B*60, N_FILTERS)

            grad_W_conv = grad_conv_flat.T @ im2col + L2 * W_conv  # (N_FILTERS, 5)
            grad_b_conv = grad_conv_flat.sum(axis=0)

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, N_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || n_filters != 8 || kernel_size != 5 || C != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    long expected = 20 + 4L * (2*d + n_filters*kernel_size + n_filters + n_filters*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *W_conv = ptr; ptr += n_filters * kernel_size;
    float *b_conv = ptr; ptr += n_filters;
    float *W_lin = ptr; ptr += n_filters * C;
    float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float input[64];
        for (int j = 0; j < d; j++) {
            float val = (xi[j] / 255.0f) * 8.0f - 4.0f;
            input[j] = (val - mean[j]) / std[j];
        }

        float max_vals[8];
        for (int f = 0; f < n_filters; f++) {
            float maxv = 0.0f;
            for (int t = 0; t <= d - kernel_size; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += input[t + kk] * W_conv[f * kernel_size + kk];
                }
                if (sum > maxv) maxv = sum;
            }
            max_vals[f] = maxv;
        }

        float scores[2];
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < n_filters; f++) {
                sum += max_vals[f] * W_lin[f * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```