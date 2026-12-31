```hypothesis
Family: label-conv1d – a single 1D convolutional layer (8 filters, kernel 3) with ReLU, global average pooling, and a linear classifier.  
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that a small convolution can detect better than per-byte linear features, while adding only ~300 parameters.  
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5 %, the extra complexity is not justified.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
F = 8          # number of filters
K = 3          # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 50
INPUT_LEN = 64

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
    assert d == INPUT_LEN
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    rng = np.random.default_rng(SEED)

    # Initialize weights
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            y_batch = y[idx]
            B = x.shape[0]

            # Forward: conv1d with padding same (pad 1)
            x_pad = np.pad(x, ((0,0), (1,1)), mode='constant')  # (B, 66)
            conv_out = np.zeros((B, F, 64), dtype=np.float32)
            for f in range(F):
                for i in range(64):
                    conv_out[:, f, i] = np.dot(x_pad[:, i:i+K], W_conv[f]) + b_conv[f]
            conv_out = np.maximum(conv_out, 0)  # ReLU
            gap = conv_out.mean(axis=2)          # (B, F)
            logits = gap @ W_lin + b_lin         # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            # Backprop linear
            dW_lin = gap.T @ dlogits + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            # Backprop GAP
            dgap = dlogits @ W_lin.T  # (B, F)
            # Backprop ReLU
            dconv = dgap[:, :, np.newaxis] * (conv_out > 0)  # (B, F, 64)
            # Backprop Conv
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for f in range(F):
                for i in range(64):
                    dW_conv[f] += (dconv[:, f, i][:, np.newaxis] * x_pad[:, i:i+K]).sum(axis=0)
                    db_conv[f] += dconv[:, f, i].sum()
            dW_conv += L2 * W_conv

            grads = [dW_conv, db_conv, dW_lin, db_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    # Magic: 0x434F4E56 ("CONV")
    # Header: magic, d, F, K, C (5 int32)
    header = struct.pack("<5i", 0x434F4E56, d, F, K, C)
    data = b""
    data += W_conv.astype("<f4").tobytes()
    data += b_conv.astype("<f4").tobytes()
    data += W_lin.astype("<f4").tobytes()
    data += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + data)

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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2 || F <= 0 || F > 64) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 20 + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(wbuf + 20);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *gap = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1] on the fly
        float in[64];
        for (int j = 0; j < 64; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1D + ReLU + Global Average Pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) {
                float val = b_conv[f];
                // kernel indices 0,1,2 correspond to t-1, t, t+1
                if (t > 0)     val += in[t-1] * W_conv[f*3 + 0];
                val += in[t] * W_conv[f*3 + 1];
                if (t < 63)    val += in[t+1] * W_conv[f*3 + 2];
                if (val > 0.0f) sum += val;
            }
            gap[f] = sum / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = b_lin[c];
            for (int f = 0; f < F; f++) s += gap[f] * W_lin[f * C + c];
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wbuf);
    free(x);
    free(gap);
    free(scores);
    return 0;
}
```