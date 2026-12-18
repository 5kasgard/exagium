```hypothesis
Family: label-cnn1d. A 1D convolutional network with 16 filters of kernel size 5, ReLU, global max-pooling, and a linear classifier. It captures local temporal patterns (spikes, frequency shifts) that per-byte linear models miss. If dev accuracy does not exceed label-linear (or matches it at higher CPU cost), the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input 64 bytes -> normalize (global mean/std) -> Conv1D(16 filters, kernel 5, stride 1, valid) -> ReLU -> GlobalMaxPool -> Linear(2) -> logits.
Training: Adam lr=1e-3, L2=1e-4, batch 64, epochs 100.
Weights format (little-endian):
  uint32 magic=0x434E4E31, int32 d=64, int32 F=16, int32 K=5, int32 C=2,
  float32 mean, float32 std,
  float32 conv_w[F*K], conv_b[F], linear_w[C*F], linear_b[C].
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
F = 16          # number of filters
K = 5           # kernel size
C = 2           # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Global normalization
    mean = float(X_bytes.mean())
    std = float(X_bytes.std() or 1.0)
    X = (X_bytes.astype(np.float32) - mean) / std   # (n, 64)

    rng = np.random.default_rng(SEED)

    # He initialization for conv weights (fan_in = K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32))
    conv_b = np.zeros(F, dtype=np.float32)
    # Linear layer (fan_in = F)
    linear_w = (rng.normal(0, math.sqrt(2.0 / F), size=(C, F)).astype(np.float32))
    linear_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        # X_batch: (B, 64)
        B = X_batch.shape[0]
        # Conv1D valid: output length = 64 - K + 1 = 60
        out_len = d - K + 1
        conv_out = np.zeros((B, out_len, F), dtype=np.float32)
        for f in range(F):
            for i in range(out_len):
                conv_out[:, i, f] = (X_batch[:, i:i+K] @ conv_w[f]) + conv_b[f]
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over time
        pool_out = relu_out.max(axis=1)   # (B, F)
        logits = pool_out @ linear_w.T + linear_b   # (B, C)
        return logits, pool_out, relu_out, conv_out

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        logits, pool_out, relu_out, conv_out = forward(X_batch)
        # Softmax cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # Gradient of loss w.r.t logits
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        # Linear layer gradients
        dlinear_w = dlogits.T @ pool_out + L2 * linear_w
        dlinear_b = dlogits.sum(axis=0)
        # Backprop through pool: only max positions get gradient
        dpool = dlogits @ linear_w   # (B, F)
        # Backprop through ReLU and max pool
        # For each filter, find max positions over time
        # We'll compute gradient w.r.t relu_out
        drelu = np.zeros_like(relu_out)   # (B, out_len, F)
        for f in range(F):
            max_pos = np.argmax(relu_out[:, :, f], axis=1)   # (B,)
            drelu[np.arange(B), max_pos, f] = dpool[:, f]
        # Backprop through ReLU
        drelu[relu_out <= 0] = 0.0
        # Backprop through conv
        dconv_w = np.zeros_like(conv_w)
        dconv_b = np.zeros_like(conv_b)
        for f in range(F):
            for i in range(out_len):
                dconv_w[f] += (X_batch[:, i:i+K].T @ drelu[:, i, f])
                dconv_b[f] += drelu[:, i, f].sum()
        dconv_w += L2 * conv_w
        return loss, [dconv_w, dconv_b, dlinear_w, dlinear_b]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss
            batches += 1
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * (gr * gr)
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Optional: print progress
        # print(f"Epoch {epoch+1}/{EPOCHS}, loss={epoch_loss/batches:.4f}", file=sys.stderr)

    # Pack weights
    # magic, d, F, K, C, mean, std
    header = struct.pack("<5if", 0x434E4E31, d, F, K, C, mean, std)
    # conv_w (F, K) -> row-major: F*K floats
    # conv_b (F,)
    # linear_w (C, F) -> row-major: C*F floats
    # linear_b (C,)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            linear_w.astype("<f4").tobytes() +
            linear_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;

    /* Parse header */
    if (nw < 4 + 4*5 + 2*4) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = *(uint32_t*)wbuf;
    if (magic != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t*)(wbuf + 4);
    int d = hd[0], F = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad dims\n"); return 3; }
    float *fp = (float*)(hd + 4);
    float mean = fp[0], std = fp[1];
    float *conv_w = fp + 2;
    float *conv_b = conv_w + (long)F * K;
    float *linear_w = conv_b + F;
    float *linear_b = linear_w + (long)C * F;
    long expected = 4 + 4*5 + 2*4 + 4L * ((long)F*K + F + (long)C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    int out_len = d - K + 1;   // 60
    float *conv_out = malloc(sizeof(float) * out_len * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize input */
        float x_norm[64];
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean) / std;

        /* Conv1D + ReLU */
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) sum += x_norm[t + kk] * conv_w[f * K + kk];
                float relu = sum > 0 ? sum : 0;
                conv_out[t * F + f] = relu;
                if (relu > max_val) max_val = relu;
            }
            pool_out[f] = max_val;
        }

        /* Linear layer */
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * linear_w[c * F + f];
            logits[c] = sum;
        }

        /* Argmax */
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pool_out); free(logits);
    free(wbuf); free(xbuf);
    return 0;
}
```