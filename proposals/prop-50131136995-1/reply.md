```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 5, ReLU, global max-pool, linear) on per-position z-scored bytes. Anomalies (spike, level shift, frequency change) are local temporal patterns; weight-sharing across time should capture them better than per-position linear weights. If it fails to beat label-linear, the anomalies may not be translation-invariant or the sinusoid phase variation breaks weight-sharing.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, valid) -> ReLU -> GlobalMaxPool -> Dense(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic=0x434E5631, d, k, F, C; float32 mean[d], std[d], W_conv[F][k], b_conv[F], W_dense[C][F], b_dense[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
KERNEL, FILTERS = 5, 8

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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # parameters
    # conv: (F, k)
    W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    # dense: (C, F)
    W_dense = (rng.uniform(-1, 1, (C, FILTERS)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pool_len = d - KERNEL + 1  # 60

    def forward_batch(xb):  # xb: (b, d)
        # conv
        bsz = xb.shape[0]
        conv_out = np.zeros((bsz, pool_len, FILTERS), np.float32)
        for f in range(FILTERS):
            wf = W_conv[f]
            bf = b_conv[f]
            for p in range(pool_len):
                conv_out[:, p, f] = xb[:, p:p+KERNEL] @ wf + bf
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool
        pooled = conv_out.max(axis=1)  # (bsz, F)
        # dense
        logits = pooled @ W_dense.T + b_dense  # (bsz, C)
        return conv_out, pooled, logits

    def softmax_crossentropy(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(yy)), yy] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(yy)), yy] -= 1.0
        grad /= len(yy)
        return loss, grad.astype(np.float32)

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            # forward
            conv_out, pooled, logits = forward_batch(xb)
            loss, dlogits = softmax_crossentropy(logits, yb)

            # backward
            # dense
            dW_dense = dlogits.T @ pooled + L2 * W_dense
            db_dense = dlogits.sum(axis=0)
            dpooled = dlogits @ W_dense  # (bsz, F)

            # max pool: gradient only to max positions
            dconv = np.zeros_like(conv_out)
            for f in range(FILTERS):
                max_pos = conv_out[:, :, f].argmax(axis=1)
                dconv[np.arange(bsz), max_pos, f] = dpooled[:, f]

            # ReLU
            dconv[conv_out == 0] = 0

            # conv
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for f in range(FILTERS):
                for p in range(pool_len):
                    x_slice = xb[:, p:p+KERNEL]  # (bsz, k)
                    dW_conv[f] += x_slice.T @ dconv[:, p, f]
                    db_conv[f] += dconv[:, p, f].sum()
            dW_conv += L2 * W_conv

            grads = [dW_conv, db_conv, dW_dense, db_dense]
            t = epoch * (n // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x434E5631  # "CNV1"
    out = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weight format: magic(0x434E5631), d, k, F, C; float32 mean[d], std[d],
 * W_conv[F][k], b_conv[F], W_dense[C][F], b_dense[C]. All little-endian. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || k != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int pool_len = d - k + 1;  // 60
    size_t expected = 20 + (size_t)(d + d + F*k + F + C*F + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (size_t)F * k;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + (size_t)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * pool_len * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * k;
            float bf = b_conv[f];
            for (int p = 0; p < pool_len; p++) {
                float sum = bf;
                for (int kk = 0; kk < k; kk++) sum += xn[p + kk] * wf[kk];
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];  // p=0
            for (int p = 1; p < pool_len; p++) {
                float v = conv_out[p * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_dense[c * F + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```