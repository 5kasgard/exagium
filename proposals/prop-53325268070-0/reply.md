```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 3, ReLU, global max‑pool, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear model cannot capture well. A 1‑D convolution with max‑pooling detects such motifs with minimal parameters (~50) and very low inference cost.
Failure signal: If dev accuracy does not exceed label‑linear by ≥1 % the extra complexity is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: input (L=64, C=1) -> Conv1D(8 filters, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Weights exported as: magic 0x434E4E31, L, C, F, K, num_classes; float32 conv_w[F,K], conv_b[F], fc_w[C,F], fc_b[C]."""
import json, math, struct, sys
from numpy.lib.stride_tricks import as_strided

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

F = 8          # number of filters
K = 3          # kernel size
PAD = K // 2   # 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    L = card["input"]["bytes"]          # 64
    C_in = 1
    C_out = card["classes"]             # 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, L)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5
    X = X.reshape(n, L, C_in)           # (n, 64, 1)

    rng = np.random.default_rng(SEED)

    # He init for conv, Xavier for fc
    conv_w = (rng.normal(0, math.sqrt(2.0 / (C_in * K)), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / (F + C_out)), (C_out, F)).astype(np.float32))
    fc_b = np.zeros(C_out, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]                     # (B, L, 1)
            yy = y[idx]
            B = x.shape[0]

            # ---- Forward ----
            # Pad: (B, L+2, 1)
            x_pad = np.pad(x, ((0,0),(PAD,PAD),(0,0)), mode='constant')
            # Strided view to get patches (B, L, K)
            patches = as_strided(x_pad,
                                 shape=(B, L, K),
                                 strides=(x_pad.strides[0], x_pad.strides[1], x_pad.strides[1]))
            # Conv: (B, L, F)
            conv_out = patches @ conv_w.T + conv_b
            relu_out = np.maximum(conv_out, 0)
            # Global max pool over L -> (B, F)
            pool_out = np.max(relu_out, axis=1)
            # Argmax positions for backward
            argmax = np.argmax(relu_out, axis=1)   # (B, F)
            # Linear
            logits = pool_out @ fc_w.T + fc_b       # (B, C_out)
            # Softmax + CE
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yy] + 1e-12).mean()
            loss += L2 * (np.sum(conv_w**2) + np.sum(fc_w**2))

            # ---- Backward ----
            dlogits = probs
            dlogits[np.arange(B), yy] -= 1
            dlogits /= B

            # FC gradients
            dfc_w = dlogits.T @ pool_out + 2 * L2 * fc_w
            dfc_b = dlogits.sum(axis=0)

            # Pool gradients
            dpool = dlogits @ fc_w                  # (B, F)

            # ReLU + max-pool gradients
            drelu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    pos = argmax[b, f]
                    drelu[b, pos, f] = dpool[b, f]
            dconv_out = drelu * (conv_out > 0)

            # Conv gradients
            dconv_w = np.einsum('btk,btf->fk', patches, dconv_out) + 2 * L2 * conv_w
            dconv_b = dconv_out.sum(axis=(0,1))

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- Export weights ----
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<5i", magic, L, C_in, F, K, C_out)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int L = hd[1], C_in = hd[2], F = hd[3], K = hd[4], C_out = hd[5];
    if (L != 64 || C_in != 1 || K != 3 || C_out != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 24 + 4L * (F * K + F + C_out * F + C_out);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(wbuf + 24);
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + C_out * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(L * sizeof(float));
    float *conv_out = malloc(L * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C_out * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Normalize to [-1,1]
        for (int t = 0; t < L; t++) in_f[t] = (xi[t] - 127.5f) / 127.5f;

        // Conv1D with padding=1
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < L; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < L) sum += in_f[idx] * conv_w[f * K + kk];
                }
                float relu = sum > 0 ? sum : 0;
                conv_out[t * F + f] = relu;
                if (relu > max_val) max_val = relu;
            }
            pool_out[f] = max_val;
        }

        // Linear
        for (int c = 0; c < C_out; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[c * F + f];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C_out; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wbuf); free(x); free(in_f); free(conv_out); free(pool_out); free(logits);
    return 0;
}
```