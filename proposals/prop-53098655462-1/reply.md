```hypothesis
The family "label-tcn1" uses a tiny 1D CNN (4 filters, kernel 5) with global max pooling and a linear classifier,
preceded by per-position z-scoring. It should capture local temporal patterns (spikes, level shifts, frequency changes)
better than the per-byte linear model, while remaining extremely fast (≈1500 ops/item). If dev accuracy does not
exceed label-linear by at least 0.5%, the hypothesis fails.
```
```python
"""label-tcn1: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(4 filters, kernel=5, stride=1, valid) -> ReLU -> GlobalMaxPool -> Linear(2).
Deterministic (seed 1), single thread, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x54434E31, d, num_filters, kernel_size, C; float32 mean[d], std[d], conv_W[F*K], conv_b[F], lin_W[F*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE = 4, 5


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
    C = card["classes"]
    assert d == 64 and C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization stats
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, d)

    rng = np.random.default_rng(SEED)
    F, K = NUM_FILTERS, KERNEL_SIZE
    # He initialization for conv
    conv_W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Linear layer from F to C
    lin_W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (batch, d)
        batch = x.shape[0]
        # conv valid: (batch, F, d-K+1)
        out_len = d - K + 1
        conv_out = np.zeros((batch, F, out_len), np.float32)
        for f in range(F):
            for i in range(out_len):
                conv_out[:, f, i] = x[:, i:i+K] @ conv_W[f] + conv_b[f]
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.max(axis=2)  # (batch, F)
        logits = pool_out @ lin_W + lin_b  # (batch, C)
        return conv_out, relu_out, pool_out, logits

    def backward(x, yy, conv_out, relu_out, pool_out, logits):
        batch = x.shape[0]
        out_len = d - K + 1
        # softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yy] -= 1.0
        dlogits = probs / batch  # (batch, C)

        # linear gradients
        dlin_W = pool_out.T @ dlogits + L2 * lin_W
        dlin_b = dlogits.sum(axis=0)
        dpool = dlogits @ lin_W.T  # (batch, F)

        # pool gradient (max pooling)
        drelu = np.zeros_like(relu_out)
        for f in range(F):
            # indices of max along time
            max_idx = conv_out[:, f, :].argmax(axis=1)
            for b in range(batch):
                drelu[b, f, max_idx[b]] = dpool[b, f]

        # ReLU gradient
        drelu[conv_out <= 0] = 0

        # conv gradients
        dconv_W = np.zeros_like(conv_W)
        dconv_b = np.zeros_like(conv_b)
        for f in range(F):
            for i in range(out_len):
                dconv_W[f] += (x[:, i:i+K].T @ drelu[:, f, i]).astype(np.float32)
                dconv_b[f] += drelu[:, f, i].sum()
        dconv_W += L2 * conv_W

        return [dconv_W, dconv_b, dlin_W, dlin_b]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            conv_out, relu_out, pool_out, logits = forward(xb)
            grads = backward(xb, yb, conv_out, relu_out, pool_out, logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, F, K, C)
    payload = b""
    payload += mu.astype("<f4").tobytes()
    payload += sd.astype("<f4").tobytes()
    payload += conv_W.astype("<f4").tobytes()
    payload += conv_b.astype("<f4").tobytes()
    payload += lin_W.astype("<f4").tobytes()
    payload += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + payload)


if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (64). Output record: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_W = sd + d;
    const float *conv_b = conv_W + (long)F * K;
    const float *lin_W = conv_b + F;
    const float *lin_b = lin_W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc(F * (d - K + 1) * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d valid + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += xnorm[t + kk] * w[kk];
                conv_out[f * out_len + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f * out_len];
            for (int t = 1; t < out_len; t++) {
                float v = conv_out[f * out_len + t];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_W[f * C + c];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xnorm); free(conv_out); free(pool_out); free(logits);
    if (x) free(x); free(wb);
    return 0;
}
```