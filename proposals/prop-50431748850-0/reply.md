```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-position model cannot capture. A small 1D convolution (8 filters, kernel 3) with ReLU and max pooling extracts these motifs efficiently.  
Failure signal: If dev accuracy does not beat label-linear by ≥1% (absolute), the added complexity is not justified.
```

```python
import json, math, struct, sys
import numpy as np

K = 8
KERNEL_SIZE = 3
SEED = 1
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 50
L2 = 1e-4
VAL_RATIO = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)

    n = X.shape[0]
    val_size = int(n * VAL_RATIO)
    train_X, train_y = X[:-val_size], y[:-val_size]
    val_X, val_y = X[-val_size:], y[-val_size:]

    mean = train_X.mean(axis=0).astype(np.float32)
    std = train_X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X_raw):
        return ((X_raw.astype(np.float32) - mean) / std).astype(np.float32)

    train_X_norm = normalize(train_X)
    val_X_norm = normalize(val_X)

    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(K, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(K, dtype=np.float32)
    dense_w = rng.normal(0, math.sqrt(2.0 / K), size=(C, K)).astype(np.float32)
    dense_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_norm):
        N = X_norm.shape[0]
        L = d - KERNEL_SIZE + 1
        conv_out = np.zeros((N, K, L), dtype=np.float32)
        for f in range(K):
            for k in range(KERNEL_SIZE):
                conv_out[:, f, :] += conv_w[f, k] * X_norm[:, k:k + L]
        conv_out += conv_b.reshape(1, K, 1)
        relu_out = np.maximum(conv_out, 0)
        pooled = relu_out.max(axis=2)
        logits = pooled @ dense_w.T + dense_b
        return logits, pooled, relu_out, conv_out

    def loss_and_grad(X_norm, y_true):
        N = X_norm.shape[0]
        logits, pooled, relu_out, conv_out = forward(X_norm)
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        log_probs = np.log(probs + 1e-12)
        loss = -log_probs[np.arange(N), y_true].mean()
        dlogits = probs
        dlogits[np.arange(N), y_true] -= 1.0
        dlogits /= N
        d_dense_w = dlogits.T @ pooled + L2 * dense_w
        d_dense_b = dlogits.sum(axis=0)
        d_pooled = dlogits @ dense_w
        d_relu = np.zeros_like(relu_out)
        argmax_pos = relu_out.argmax(axis=2)
        for i in range(N):
            for f in range(K):
                d_relu[i, f, argmax_pos[i, f]] = d_pooled[i, f]
        d_conv_out = d_relu
        d_conv_w = np.zeros_like(conv_w)
        d_conv_b = d_conv_out.sum(axis=(0, 2))
        L = d - KERNEL_SIZE + 1
        for f in range(K):
            for k in range(KERNEL_SIZE):
                d_conv_w[f, k] = np.sum(d_conv_out[:, f, :] * X_norm[:, k:k + L])
        d_conv_w += L2 * conv_w
        return loss, [d_conv_w, d_conv_b, d_dense_w, d_dense_b]

    best_val_acc = -1.0
    best_params = None
    best_epoch = 0
    train_n = train_X_norm.shape[0]

    for epoch in range(1, MAX_EPOCHS + 1):
        perm = rng.permutation(train_n)
        for start in range(0, train_n, BATCH):
            idx = perm[start:start + BATCH]
            X_batch = train_X_norm[idx]
            y_batch = train_y[idx]
            loss, grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_logits, _, _, _ = forward(val_X_norm)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == val_y).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch

    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_full_norm = ((X.astype(np.float32) - mean_full) / std_full).astype(np.float32)

    rng = np.random.default_rng(SEED)
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(K, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(K, dtype=np.float32)
    dense_w = rng.normal(0, math.sqrt(2.0 / K), size=(C, K)).astype(np.float32)
    dense_b = np.zeros(C, dtype=np.float32)
    params = [conv_w, conv_b, dense_w, dense_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    full_n = X_full_norm.shape[0]
    for epoch in range(1, best_epoch + 1):
        perm = rng.permutation(full_n)
        for start in range(0, full_n, BATCH):
            idx = perm[start:start + BATCH]
            X_batch = X_full_norm[idx]
            y_batch = y[idx]
            loss, grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    conv_w, conv_b, dense_w, dense_b = params

    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, K, KERNEL_SIZE, C)
    floats = []
    floats.append(mean_full)
    floats.append(std_full)
    floats.append(conv_w.ravel())
    floats.append(conv_b)
    floats.append(dense_w.ravel())
    floats.append(dense_b)
    float_bytes = b"".join(arr.astype("<f4").tobytes() for arr in floats)
    out = header + float_bytes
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k >> 8) & 255, (k >> 16) & 255, (k >> 24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *weights_buf = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)weights_buf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1];
    int K = hd[2];
    int kernel_size = hd[3];
    int C = hd[4];
    if (d != 64 || kernel_size != 3 || C != 2) { fprintf(stderr, "bad weights: unexpected dimensions\n"); return 3; }
    if (K <= 0 || K > 64) { fprintf(stderr, "bad weights: invalid K\n"); return 3; }

    long expected_floats = 2L * d + (long)K * kernel_size + K + (long)C * K + C;
    long expected_size = 20 + expected_floats * 4;
    if (nw != expected_size) { fprintf(stderr, "bad weights: size mismatch (got %ld, expected %ld)\n", nw, expected_size); return 3; }

    const float *floats = (const float *)(weights_buf + 20);
    const float *mean = floats;
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * kernel_size;
    const float *dense_w = conv_b + K;
    const float *dense_b = dense_w + (long)C * K;

    float *x_norm = (float *)malloc(d * sizeof(float));
    float *pooled = (float *)malloc(K * sizeof(float));
    float *scores = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            float s = std[j];
            x_norm[j] = (s != 0.0f) ? ((float)xi[j] - mean[j]) / s : 0.0f;
        }

        int L = d - kernel_size + 1;
        for (int f = 0; f < K; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < L; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += conv_w[f * kernel_size + kk] * x_norm[t + kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < K; f++) {
                sum += dense_w[c * K + f] * pooled[f];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(x_norm);
    free(pooled);
    free(scores);
    free(weights_buf);
    free(x);
    return 0;
}
```