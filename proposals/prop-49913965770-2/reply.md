```hypothesis
Family: label-conv1d — a 1-layer 1D CNN (16 filters, kernel 5, ReLU, global max-pool, linear head).
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; convolutions detect them anywhere in the 64-sample window, while per-position linear models cannot share pattern detectors across time.
Failure signal: Dev accuracy ≤ label-linear, or inference cost > 2× label-linear.
```
```python
"""label-conv1d: 1D CNN for fixed-size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(1→16, k=5, pad=2) → ReLU → GlobalMaxPool → Linear(16→2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

F, K, SEED = 16, 5, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434F4E56  # 'CONV'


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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # [n, d]

    # Conv weights: [F, K], bias [F]
    Wc = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    bc = np.zeros(F, np.float32)
    # FC weights: [F, C], bias [C]
    Wf = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    bf = np.zeros(C, np.float32)

    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pad = K // 2

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # [B, d]
            yb = y[idx]           # [B]

            # Forward: conv → ReLU → maxpool → linear
            B = xb.shape[0]
            # Conv: [B, d, F]
            conv_out = np.zeros((B, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    pos = k - pad
                    if pos < 0:
                        src = xb[:, :d + pos]
                        dst = conv_out[:, -pos:, f]
                    elif pos > 0:
                        src = xb[:, pos:]
                        dst = conv_out[:, :-pos, f]
                    else:
                        src = xb
                        dst = conv_out[:, :, f]
                    dst += src * Wc[f, k]
            conv_out += bc
            h = np.maximum(conv_out, 0)  # ReLU
            pooled = h.max(axis=1)       # [B, F]
            logits = pooled @ Wf + bf    # [B, C]

            # Softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backprop
            grad_Wf = pooled.T @ grad_logits + L2 * Wf
            grad_bf = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ Wf.T  # [B, F]

            # ReLU grad
            grad_h = np.zeros_like(h)
            # For each batch and filter, find max position
            max_pos = h.argmax(axis=1)  # [B, F]
            for b in range(B):
                for f in range(F):
                    grad_h[b, max_pos[b, f], f] = grad_pooled[b, f]

            # Conv grad
            grad_Wc = np.zeros_like(Wc)
            grad_bc = np.zeros_like(bc)
            for f in range(F):
                grad_bc[f] = grad_h[:, :, f].sum()
                for k in range(K):
                    pos = k - pad
                    if pos < 0:
                        src = xb[:, :d + pos]
                        gh = grad_h[:, -pos:, f]
                    elif pos > 0:
                        src = xb[:, pos:]
                        gh = grad_h[:, :-pos, f]
                    else:
                        src = xb
                        gh = grad_h[:, :, f]
                    grad_Wc[f, k] = (src * gh).sum() + L2 * Wc[f, k]

            grads = [grad_Wc, grad_bc, grad_Wf, grad_bf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # magic, d, F, K, C
    hdr = struct.pack("<5i", MAGIC, d, F, K, C)
    # mean[d], inv_std[d] (precompute 1/sd for inference)
    inv_sd = (1.0 / sd).astype(np.float32)
    body = mu.astype("<f4").tobytes() + inv_sd.astype("<f4").tobytes()
    body += Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes()
    body += Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights: magic(0x434F4E56), d, F, K, C; mean[d], inv_std[d]; Wc[F][K], bc[F]; Wf[F][C], bf[C]. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int pad = K / 2;
    size_t expected = 20 + 4 * (2 * d + F * K + F + F * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *inv_std = mean + d;
    const float *Wc = inv_std + d;
    const float *bc = Wc + F * K;
    const float *Wf = bc + F;
    const float *bf = Wf + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) * inv_std[j];

        // Conv + ReLU, track max per filter
        for (int f = 0; f < F; f++) pooled[f] = -INFINITY;
        for (int f = 0; f < F; f++) {
            const float *w = Wc + f * K;
            for (int t = 0; t < d; t++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int src = t + kk - pad;
                    if (src >= 0 && src < d) acc += xn[src] * w[kk];
                }
                float h = acc > 0.0f ? acc : 0.0f;
                if (h > pooled[f]) pooled[f] = h;
            }
        }

        // FC
        for (int c = 0; c < C; c++) logits[c] = bf[c];
        for (int f = 0; f < F; f++) {
            const float *w = Wf + f * C;
            for (int c = 0; c < C; c++) logits[c] += pooled[f] * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```