```hypothesis
A tiny 1D CNN with per-position byte normalization, 8 filters of length 5, global max pooling, and a linear classifier will capture local anomalies (spikes, level shifts, frequency changes) better than a linear model, while remaining extremely fast and lightweight. If it does not beat label-linear on dev accuracy, or if its inference cost exceeds 10k instructions per item, the hypothesis fails.
```

```python
"""cnn1d-small family for anomaly detection: 1D conv + global max pool + linear.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 30
K, L = 8, 5          # 8 filters, kernel size 5
C = 2                # classes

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization (fixed from training data)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    # Lookup table: norm[j][byte] = (byte - mu[j]) / sd[j]
    norm_table = ((np.arange(256, dtype=np.float32) - mu[:, None]) / sd[:, None]).astype(np.float32)  # (d,256)

    rng = np.random.default_rng(SEED)
    # Conv weights: (K, L)
    W_conv = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # FC weights: (K, C)
    W_fc = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(batch_x):
        # batch_x: (B, d) uint8 -> normalized (B, d)
        B = batch_x.shape[0]
        x_norm = norm_table[np.arange(d), batch_x.T].T  # (B, d)
        # Conv1D valid: (B, d-L+1, K)
        conv_out = np.zeros((B, d - L + 1, K), np.float32)
        for k in range(K):
            for l in range(L):
                conv_out[:, :, k] += x_norm[:, l:l + d - L + 1] * W_conv[k, l]
            conv_out[:, :, k] += b_conv[k]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pool over time -> (B, K)
        feat = conv_out.max(axis=1)
        # FC
        logits = feat @ W_fc + b_fc  # (B, C)
        return logits, feat, conv_out, x_norm

    def backward(batch_x, batch_y, logits, feat, conv_out, x_norm):
        B = batch_x.shape[0]
        # Softmax gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), batch_y] -= 1.0
        probs /= B  # (B, C)

        # FC gradients
        grad_W_fc = feat.T @ probs + L2 * W_fc
        grad_b_fc = probs.sum(axis=0)

        # Backprop through max pool
        grad_feat = probs @ W_fc.T  # (B, K)
        grad_conv = np.zeros_like(conv_out)
        # For each batch, each filter, find argmax over time
        for b in range(B):
            for k in range(K):
                t = conv_out[b, :, k].argmax()
                grad_conv[b, t, k] = grad_feat[b, k]

        # ReLU mask
        grad_conv[conv_out == 0] = 0

        # Conv gradients
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        for k in range(K):
            for l in range(L):
                grad_W_conv[k, l] = (grad_conv[:, :, k] * x_norm[:, l:l + d - L + 1]).sum() + L2 * W_conv[k, l]
            grad_b_conv[k] = grad_conv[:, :, k].sum()

        return [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bx, by = X[idx], y[idx]
            logits, feat, conv_out, x_norm = forward(bx)
            grads = backward(bx, by, logits, feat, conv_out, x_norm)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x434E4E31 ("CNN1")
    # int32: d, K, L, C
    # float32: norm_table [d][256] (row-major)
    # float32: W_conv [K][L], b_conv [K]
    # float32: W_fc [K][C], b_fc [C]
    out = struct.pack("<5i", 0x434E4E31, d, K, L, C)
    out += norm_table.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* cnn1d-small inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class index). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || K <= 0 || L <= 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (d * 256 + K * L + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *norm = (const float *)(hd + 5);
    const float *W_conv = norm + d * 256;
    const float *b_conv = W_conv + K * L;
    const float *W_fc = b_conv + K;
    const float *b_fc = W_fc + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_buf = malloc((d - L + 1) * K * sizeof(float));
    float *feat = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float x_norm[64];
        for (int j = 0; j < d; j++) x_norm[j] = norm[j * 256 + xi[j]];

        // Conv1D valid + ReLU
        int T = d - L + 1;
        for (int t = 0; t < T; t++) {
            for (int kk = 0; kk < K; kk++) {
                float sum = b_conv[kk];
                for (int l = 0; l < L; l++) sum += x_norm[t + l] * W_conv[kk * L + l];
                conv_buf[t * K + kk] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int kk = 0; kk < K; kk++) {
            float mx = conv_buf[kk];
            for (int t = 1; t < T; t++) {
                float v = conv_buf[t * K + kk];
                if (v > mx) mx = v;
            }
            feat[kk] = mx;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int kk = 0; kk < K; kk++) sum += feat[kk] * W_fc[kk * C + c];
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