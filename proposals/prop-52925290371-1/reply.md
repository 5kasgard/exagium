```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-position model cannot capture. A tiny 1D convolution (kernel=3, 8 filters) followed by global max pooling detects these patterns translation-invariantly with only ~50 parameters.  
Failure signal: If dev accuracy does not exceed label-linear by >1% or inference cost exceeds 2× label-linear, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input (64,) -> per-position z-score -> Conv1D(1->8, k=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(8->2).
Exported weights: magic 0x434E4E31, d, C, F, K, mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3          # filters, kernel size
MAGIC = 0x434E4E31   # "CNN1"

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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2 and card["input"]["bytes"] == 64

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    mu32 = mu.astype(np.float32)
    sd32 = sd.astype(np.float32)
    Xn = ((X.astype(np.float32) - mu32) / sd32)[:, :, None]   # (N, 64, 1)

    # parameters
    # conv: (F, 1, K) -> we store as (F, K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    shapes = [p.shape for p in params]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx = np.arange(n)

    for ep in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s+BATCH]
            x = Xn[batch_idx]          # (b, 64, 1)
            yy = y[batch_idx]
            b = x.shape[0]

            # ---- forward ----
            # pad x to (b, 66, 1)
            xpad = np.pad(x, ((0,0),(1,1),(0,0)), mode='constant')
            # windows (b, 64, K)
            windows = np.lib.stride_tricks.sliding_window_view(xpad, K, axis=1).squeeze(-1)
            # conv: (b, 64, F)
            conv_out = np.einsum('bij,fj->bif', windows, conv_w) + conv_b
            relu_out = np.maximum(conv_out, 0)
            # global max pool over time -> (b, F)
            pooled = relu_out.max(axis=1)
            logits = pooled @ lin_w + lin_b          # (b, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(b), yy] + 1e-12).mean()
            # L2
            loss += L2 * sum((p*p).sum() for p in params)

            # ---- backward ----
            # dlogits (b, C)
            dlogits = probs.copy()
            dlogits[np.arange(b), yy] -= 1.0
            dlogits /= b

            # linear
            dlin_w = pooled.T @ dlogits + 2 * L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpooled = dlogits @ lin_w.T                # (b, F)

            # max pool: gradient only to max positions
            drelu = np.zeros_like(relu_out)
            max_pos = relu_out.argmax(axis=1)          # (b, F)
            drelu[np.arange(b)[:,None], max_pos, np.arange(F)] = dpooled

            # ReLU
            dconv = drelu * (conv_out > 0)

            # conv
            # dconv_w: (F, K) = sum over batch and time of dconv[:,t,f] * windows[:,t,:]
            dconv_w = np.einsum('bif,bik->fk', dconv, windows) + 2 * L2 * conv_w
            dconv_b = dconv.sum(axis=(0,1))
            # dwindows not needed further

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # ---- export ----
    conv_w, conv_b, lin_w, lin_b = params
    out = struct.pack("<5i", MAGIC, d, C, F, K)
    out += mu32.tobytes() + sd32.tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 4L*d*2 + 4L*F*K + 4L*F + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + F*K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float xnorm[64];
    float conv_out[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mu[j]) / sd[j];
        }

        // conv1d with padding=1 (output length 64)
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // padding=1
                    float xv = (idx >= 0 && idx < d) ? xnorm[idx] : 0.0f;
                    sum += xv * conv_w[f*K + kk];
                }
                conv_out[t][f] = sum;
            }
        }

        // ReLU + global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t][f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[f*C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```