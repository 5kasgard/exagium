```hypothesis
Family: label-rnn1 (vanilla RNN, tanh, 32 hidden units).
Why: Anomalies are temporal disruptions in sinusoidal signals; an RNN maintains phase/amplitude state to detect deviations better than per-position linear models.
Failure: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```
```python
"""label-rnn1: vanilla RNN (tanh) for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x524E4E31, d, H, C; float32 W_xh[H], W_hh[H*H], b_h[H], W_hy[H*C], b_y[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS, H = 1, 3e-3, 1e-4, 64, 50, 32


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # normalize bytes to [-1, 1]
    Xf = (X.astype(np.float32) / 255.0) * 2.0 - 1.0

    rng = np.random.default_rng(SEED)
    # Glorot init for tanh
    W_xh = rng.normal(0, math.sqrt(6.0 / (1 + H)), (H,)).astype(np.float32)
    W_hh = rng.normal(0, math.sqrt(6.0 / (H + H)), (H, H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = rng.normal(0, math.sqrt(6.0 / (H + C)), (H, C)).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [W_xh, W_hh, b_h, W_hy, b_y]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xf[idx], y[idx]
            B = len(yb)

            # forward
            h = np.zeros((B, H), np.float32)
            hs = np.zeros((B, d, H), np.float32)
            for step in range(d):
                x_step = xb[:, step]
                pre = x_step[:, None] * W_xh + h @ W_hh + b_h
                h = np.tanh(pre)
                hs[:, step] = h
            logits = h @ W_hy + b_y

            # loss + softmax grad
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # backward
            dW_hy = hs[:, -1].T @ dlogits
            db_y = dlogits.sum(axis=0)
            dh = dlogits @ W_hy.T

            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)

            for step in reversed(range(d)):
                h_t = hs[:, step]
                dtanh = (1 - h_t * h_t) * dh
                x_step = xb[:, step]
                dW_xh += (x_step[:, None] * dtanh).sum(axis=0)
                h_prev = hs[:, step - 1] if step > 0 else np.zeros((B, H))
                dW_hh += h_prev.T @ dtanh
                db_h += dtanh.sum(axis=0)
                dh = dtanh @ W_hh.T

            # L2 grads
            dW_xh += L2 * W_xh
            dW_hh += L2 * W_hh
            dW_hy += L2 * W_hy

            grads = [dW_xh, dW_hh, db_h, dW_hy, db_y]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x524E4E31  # 'RNN1'
    out = struct.pack("<4i", magic, d, H, C)
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rnn1 inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (quantized [-4,4] -> 0..255). Output: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 32 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_xh = (const float *)(hd + 4);
    const float *W_hh = W_xh + H;
    const float *b_h  = W_hh + (long)H * H;
    const float *W_hy = b_h  + H;
    const float *b_y  = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int u = 0; u < H; u++) h[u] = 0.0f;

        for (int step = 0; step < d; step++) {
            float x_val = (xi[step] / 255.0f) * 2.0f - 1.0f;
            for (int u = 0; u < H; u++) {
                float sum = x_val * W_xh[u] + b_h[u];
                for (int v = 0; v < H; v++) sum += h[v] * W_hh[v * H + u];
                h[u] = tanhf(sum);
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int u = 0; u < H; u++) sum += h[u] * W_hy[u * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(logits);
    return 0;
}
```