```hypothesis
The anomaly detection task involves temporal patterns (spike, level shift, frequency change) in 64-sample windows.
A 1D CNN with a few filters can capture local temporal features (edges, frequency shifts) and pool them globally,
achieving higher accuracy than a linear model on raw bytes while remaining very lightweight (~200 parameters).
If the CNN does not beat linear, it suggests the anomalies are not captured by local filters or the signal-to-noise is too low.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64) -> normalize per position -> Conv1d(8 filters, kernel=5) -> ReLU -> GlobalAvgPool -> Linear(2).
Deterministic (seed 1), single thread, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

N_FILTERS = 8
KERNEL_SIZE = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31  # 'CNN1' little-endian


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # Per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, d)

    rng = np.random.default_rng(SEED)
    # Conv weights: (n_filters, kernel_size)
    Wc = (rng.uniform(-1, 1, (N_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    bc = np.zeros(N_FILTERS, np.float32)
    # FC weights: (n_filters, C)
    Wf = (rng.uniform(-1, 1, (N_FILTERS, C)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    bf = np.zeros(C, np.float32)

    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    out_len = d - KERNEL_SIZE + 1  # 60

    def forward(Xb):
        # Xb: (batch, d)
        # Conv
        batch = Xb.shape[0]
        conv_out = np.zeros((batch, out_len, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, :, f] += Xb[:, k:k+out_len] * Wc[f, k]
        conv_out += bc
        # ReLU
        h = np.maximum(conv_out, 0)
        # Global average pooling
        pooled = h.mean(axis=1)  # (batch, N_FILTERS)
        # Linear
        logits = pooled @ Wf + bf
        return logits, pooled, h, conv_out

    def backward(Xb, yb, logits, pooled, h, conv_out):
        batch = Xb.shape[0]
        # Softmax gradient
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        grad_logits = probs / batch  # (batch, C)

        # FC gradients
        grad_Wf = pooled.T @ grad_logits + L2 * Wf
        grad_bf = grad_logits.sum(axis=0)

        # Pooled gradient
        grad_pooled = grad_logits @ Wf.T  # (batch, N_FILTERS)

        # GlobalAvgPool gradient: distribute evenly over time
        grad_h = grad_pooled[:, None, :] / out_len  # (batch, 1, N_FILTERS)
        grad_h = np.repeat(grad_h, out_len, axis=1)  # (batch, out_len, N_FILTERS)

        # ReLU gradient
        grad_conv = grad_h * (conv_out > 0)

        # Conv gradients
        grad_Wc = np.zeros_like(Wc)
        grad_bc = np.zeros_like(bc)
        for f in range(N_FILTERS):
            for k in range(KERNEL_SIZE):
                grad_Wc[f, k] = np.sum(Xb[:, k:k+out_len] * grad_conv[:, :, f]) + L2 * Wc[f, k]
            grad_bc[f] = np.sum(grad_conv[:, :, f])

        return [grad_Wc, grad_bc, grad_Wf, grad_bf]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = Xn[idx], y[idx]
            logits, pooled, h, conv_out = forward(Xb)
            grads = backward(Xb, yb, logits, pooled, h, conv_out)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Format: magic, d, n_filters, kernel_size, C
    # then mean[d], std[d] (float32)
    # then Wc[n_filters*kernel_size], bc[n_filters], Wf[n_filters*C], bf[C] (all float32)
    header = struct.pack("<5i", MAGIC, d, N_FILTERS, KERNEL_SIZE, C)
    body = (
        mu.tobytes() + sd.tobytes() +
        Wc.tobytes() + bc.tobytes() +
        Wf.tobytes() + bf.tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0/1).
 * Weights format: magic(0x434E4E31), d, n_filters, kernel_size, C (int32 each)
 * then mean[d], std[d] (float32), then conv_w[n_filters*kernel_size], conv_b[n_filters],
 * fc_w[n_filters*C], fc_b[C] (all float32, little-endian). */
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
    int d = hd[1], NF = hd[2], KS = hd[3], C = hd[4];
    if (d <= 0 || NF <= 0 || KS <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    int out_len = d - KS + 1;
    if (out_len <= 0) { fprintf(stderr, "kernel too large\n"); return 3; }
    size_t expected = 20
        + (size_t)d * 4 * 2                     // mean, std
        + (size_t)NF * KS * 4 + (size_t)NF * 4  // conv_w, conv_b
        + (size_t)NF * C * 4 + (size_t)C * 4;   // fc_w, fc_b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)NF * KS;
    const float *fc_w = conv_b + NF;
    const float *fc_b = fc_w + (size_t)NF * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * out_len * NF);
    float *pooled = malloc(sizeof(float) * NF);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv + ReLU
        for (int f = 0; f < NF; f++) {
            const float *wf = conv_w + f * KS;
            float *out_f = conv_out + f * out_len;
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < KS; kk++) {
                    sum += xnorm[t + kk] * wf[kk];
                }
                out_f[t] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < NF; f++) {
            float sum = 0;
            const float *out_f = conv_out + f * out_len;
            for (int t = 0; t < out_len; t++) sum += out_f[t];
            pooled[f] = sum / out_len;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < NF; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```