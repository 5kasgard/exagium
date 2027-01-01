```hypothesis
Family: label-cnn1d. A tiny 1D CNN (16 filters, kernel 5, global max-pool, linear) exploits local temporal structure of spikes, level shifts, and frequency changes. Weight sharing across 64 positions gives strong inductive bias for this 1-D signal task, while the model stays extremely small (~130 params) for fast inference. If dev accuracy does not beat label-linear, the anomalies are not local or the linear per-position embeddings already capture them.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
OUT_CHANNELS = 16
KERNEL_SIZE = 5
NUM_CLASSES = 2
INPUT_LEN = 64  # will be overridden by card


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    global INPUT_LEN
    card = json.load(open(sys.argv[1]))
    INPUT_LEN = card["input"]["bytes"]
    assert INPUT_LEN == 64, "This model expects 64-byte inputs"

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, INPUT_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize bytes to roughly [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    rng = np.random.default_rng(SEED)

    # Parameters
    conv_w = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL_SIZE)), (OUT_CHANNELS, 1, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(OUT_CHANNELS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / OUT_CHANNELS), (NUM_CLASSES, OUT_CHANNELS)).astype(np.float32)
    fc_b = np.zeros(NUM_CLASSES, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    param_names = ["conv_w", "conv_b", "fc_w", "fc_b"]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute sliding window view indices for speed
    # We'll use as_strided in the loop to avoid copying
    from numpy.lib.stride_tricks import sliding_window_view

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, 64)
            yy = y[idx]         # (B,)

            # ----- Forward -----
            # (B, 1, 64) -> sliding windows -> (B, 1, 60, 5) -> (B, 60, 5)
            x_3d = x[:, np.newaxis, :]  # (B,1,64)
            windows = sliding_window_view(x_3d, window_shape=KERNEL_SIZE, axis=-1)  # (B,1,60,5)
            windows = windows.reshape(-1, KERNEL_SIZE)  # (B*60, 5)

            # Conv: (B*60, 5) @ (5, 16) -> (B*60, 16)
            conv_out = windows @ conv_w.reshape(-1, OUT_CHANNELS).T  # (B*60, 16)
            conv_out += conv_b
            conv_out = conv_out.reshape(-1, 60, OUT_CHANNELS)  # (B, 60, 16)

            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # Global max pool over time (axis=1)
            pool_out = np.max(relu_out, axis=1)  # (B, 16)
            max_indices = np.argmax(relu_out, axis=1)  # (B, 16)

            # Linear
            logits = pool_out @ fc_w.T + fc_b  # (B, 2)

            # Softmax + cross-entropy
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

            # Gradient of loss w.r.t logits
            dlogits = probs.copy()
            dlogits[np.arange(len(yy)), yy] -= 1.0
            dlogits /= len(yy)  # (B, 2)

            # ----- Backward -----
            # Linear
            dfc_w = dlogits.T @ pool_out  # (2, 16)
            dfc_b = np.sum(dlogits, axis=0)  # (2,)
            dpool = dlogits @ fc_w  # (B, 16)

            # Max pool backward
            drelu = np.zeros_like(relu_out)  # (B, 60, 16)
            # Use advanced indexing to scatter gradients to max positions
            b_idx = np.arange(len(yy))[:, np.newaxis]  # (B,1)
            c_idx = np.arange(OUT_CHANNELS)[np.newaxis, :]  # (1,16)
            drelu[b_idx, max_indices, c_idx] = dpool

            # ReLU backward
            drelu[relu_out == 0] = 0

            # Conv backward
            dconv = drelu.reshape(-1, OUT_CHANNELS)  # (B*60, 16)
            dconv_b = np.sum(dconv, axis=0)  # (16,)
            dconv_w = windows.T @ dconv  # (5, 16) -> need (16,1,5)
            dconv_w = dconv_w.T.reshape(OUT_CHANNELS, 1, KERNEL_SIZE)

            # L2 regularization gradients (only on weights, not biases)
            dconv_w += L2 * conv_w
            dfc_w += L2 * fc_w

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- Export weights -----
    # Magic: 0x434E4E31 ("CNN1" little-endian)
    magic = 0x434E4E31
    header = struct.pack("<iiiiii", magic, INPUT_LEN, 1, OUT_CHANNELS, KERNEL_SIZE, NUM_CLASSES)
    # Flatten in order: conv_w (16,1,5), conv_b (16), fc_w (2,16), fc_b (2)
    weight_bytes = (
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + weight_bytes)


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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int input_len = hd[1];
    int in_channels = hd[2];
    int out_channels = hd[3];
    int kernel_size = hd[4];
    int num_classes = hd[5];
    if (input_len != 64 || in_channels != 1 || out_channels != 16 || kernel_size != 5 || num_classes != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    size_t expected = 24
        + (size_t)out_channels * in_channels * kernel_size * 4
        + (size_t)out_channels * 4
        + (size_t)num_classes * out_channels * 4
        + (size_t)num_classes * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wbuf + 24);
    const float *conv_w = p; p += out_channels * in_channels * kernel_size;
    const float *conv_b = p; p += out_channels;
    const float *fc_w = p; p += num_classes * out_channels;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[60][16];
    float pool_out[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != input_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, input_len); return 3; }

        // Normalize bytes to [-1,1]
        for (int j = 0; j < input_len; j++) {
            in_f[j] = (xi[j] - 127.5f) / 127.5f;
        }

        // Conv1D + ReLU
        for (int oc = 0; oc < out_channels; oc++) {
            float max_val = -1e30f;
            for (int t = 0; t <= input_len - kernel_size; t++) {
                float sum = conv_b[oc];
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += in_f[t + kk] * conv_w[(oc * in_channels * kernel_size) + kk];
                }
                float relu = sum > 0 ? sum : 0;
                conv_out[t][oc] = relu;
                if (relu > max_val) max_val = relu;
            }
            pool_out[oc] = max_val;
        }

        // Linear
        for (int c = 0; c < num_classes; c++) {
            float sum = fc_b[c];
            for (int oc = 0; oc < out_channels; oc++) {
                sum += pool_out[oc] * fc_w[c * out_channels + oc];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```