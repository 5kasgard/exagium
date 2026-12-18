```hypothesis
Family: label-conv1d (1D CNN with byte embeddings, kernel=3, 16 filters, global max-pool, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small convolution can detect better than per-position linear models. The model is tiny (~2.5K params) so inference stays fast.
Failure signal: If dev accuracy does not exceed label-linear by ≥1% (absolute) or instructions/item exceed label-linear by >2×, the family is not justified.
```
```python
import json, math, struct, sys
import numpy as np

E = 8          # embedding dimension
K = 16         # number of conv filters
KERNEL = 3     # kernel size (odd)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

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
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 1/math.sqrt(E), (256, E))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0/(KERNEL*E)), (K, KERNEL*E))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0/K), (K, C))).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [emb, W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]          # (B, 64)
            y_batch = y[idx]          # (B,)
            B = len(idx)

            # Forward
            x_emb = emb[x_batch]                          # (B, 64, E)
            pad = np.zeros((B, 2, E), np.float32)
            x_pad = np.concatenate([pad, x_emb, pad], axis=1)   # (B, 66, E)
            # sliding windows: (B, 64, KERNEL, E) -> (B, 64, KERNEL*E)
            windows = np.lib.stride_tricks.sliding_window_view(x_pad, (KERNEL, E), axis=(1,2))
            windows = windows.reshape(B, 64, KERNEL*E)
            conv_out = windows @ W_conv.T + b_conv        # (B, 64, K)
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=1)                 # (B, K)
            logits = pooled @ W_fc + b_fc                 # (B, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            # Backward
            grad_W_fc = pooled.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_fc.T            # (B, K)

            # Max-pool backward (distribute to all max positions)
            max_mask = (relu_out == pooled[:, None, :])
            grad_relu = np.zeros_like(relu_out)
            for i in range(B):
                for k in range(K):
                    grad_relu[i, max_mask[i, :, k], k] = grad_pooled[i, k]

            grad_conv = grad_relu * (conv_out > 0)        # (B, 64, K)

            grad_conv_flat = grad_conv.reshape(-1, K)
            windows_flat = windows.reshape(-1, KERNEL*E)
            grad_W_conv = grad_conv_flat.T @ windows_flat + L2 * W_conv
            grad_b_conv = grad_conv_flat.sum(axis=0)
            grad_windows = grad_conv_flat @ W_conv        # (B*64, KERNEL*E)
            grad_windows = grad_windows.reshape(B, 64, KERNEL*E)

            # Embedding gradient via inverse sliding window
            grad_x_pad = np.zeros((B, 66, E), np.float32)
            for k_off in range(KERNEL):
                grad_x_pad[:, k_off:k_off+64, :] += grad_windows[:, :, k_off*E:(k_off+1)*E]
            grad_emb_batch = grad_x_pad[:, 2:-2, :]       # (B, 64, E)
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, x_batch.ravel(), grad_emb_batch.reshape(-1, E))

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save: magic, d, E, K, C, kernel; then float32 arrays
    out = struct.pack("<6i", 0x434E4E31, d, E, K, C, KERNEL)
    out += emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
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
#include <float.h>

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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], C = hd[4], kernel = hd[5];
    if (C < 1 || C > 256 || kernel != 3 || d != 64) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected_floats = 256L * E + K * kernel * E + K + K * C + C;
    if (nw != 24 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256 * E;
    const float *b_conv = W_conv + K * kernel * E;
    const float *W_fc = b_conv + K;
    const float *b_fc = W_fc + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float max_val[16];  // K <= 16
    float logits[2];    // C <= 2

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int f = 0; f < K; f++) max_val[f] = -FLT_MAX;

        for (int t = 0; t < d; t++) {
            for (int f = 0; f < K; f++) {
                float sum = b_conv[f];
                for (int k_off = 0; k_off < kernel; k_off++) {
                    int p = t - 1 + k_off;
                    if (p >= 0 && p < d) {
                        unsigned char byte_val = xi[p];
                        const float *emb_ptr = emb + byte_val * E;
                        const float *w_ptr = W_conv + f * kernel * E + k_off * E;
                        for (int e = 0; e < E; e++) sum += emb_ptr[e] * w_ptr[e];
                    }
                }
                if (sum < 0) sum = 0;  // ReLU
                if (sum > max_val[f]) max_val[f] = sum;
            }
        }

        for (int c = 0; c < C; c++) {
            float s = b_fc[c];
            for (int f = 0; f < K; f++) s += max_val[f] * W_fc[f * C + c];
            logits[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```