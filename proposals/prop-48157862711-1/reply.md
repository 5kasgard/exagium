```hypothesis
Family: label-rnn (small vanilla RNN with tanh, trained by BPTT).
Why: Character-level language modeling benefits from sequential processing; a 128-unit RNN captures 16-step dependencies better than n-grams or bag-of-bytes MLPs, while staying tiny (33k parameters) and fast (16 matrix-vector multiplies per item).
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference > 50k Ir/item, the family does not meet the goal.
```

```python
"""label-rnn: vanilla RNN (tanh) for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  uint32 magic=0x524E4E01, uint32 d=16, uint32 H, uint32 C=65
  float32 W_xh[H][C], W_hh[H][H], b_h[H], W_hy[C][H], b_y[C]"""
import json, math, struct, sys

import numpy as np

H = 128
SEED, LR, L2, BATCH, EPOCHS, CLIP = 1, 1e-3, 1e-4, 64, 20, 5.0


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
    assert d == 16 and C == 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int32)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Xavier init
    W_xh = (rng.normal(0, math.sqrt(2.0 / (C + H)), (H, C))).astype(np.float32)
    W_hh = (rng.normal(0, math.sqrt(2.0 / (H + H)), (H, H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.normal(0, math.sqrt(2.0 / (H + C)), (C, H))).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [W_xh, W_hh, b_h, W_hy, b_y]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = xb.shape[0]

            # forward
            h = np.zeros((bsz, H), np.float32)
            hs = [h.copy()]
            for step in range(d):
                x = xb[:, step]  # (bsz,)
                # h = tanh(W_xh[:, x].T + h @ W_hh.T + b_h)
                h = np.tanh(W_xh[:, x].T + h @ W_hh.T + b_h)
                hs.append(h.copy())
            logits = h @ W_hy.T + b_y  # (bsz, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs_y = probs[np.arange(bsz), yb]
            loss = -np.log(probs_y + 1e-12).mean()

            # backward
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            dW_hy = np.zeros_like(W_hy)
            db_y = np.zeros_like(b_y)

            # output layer gradients
            dlogits = probs.copy()
            dlogits[np.arange(bsz), yb] -= 1.0
            dlogits /= bsz
            dW_hy = dlogits.T @ h + L2 * W_hy
            db_y = dlogits.sum(axis=0) + L2 * b_y
            dh = dlogits @ W_hy  # (bsz, H)

            # BPTT
            for step in reversed(range(d)):
                h_t = hs[step + 1]
                h_prev = hs[step]
                dtanh = (1 - h_t * h_t) * dh  # (bsz, H)
                x = xb[:, step]
                # W_xh gradients: each sample adds dtanh[i] to column x[i]
                for i in range(bsz):
                    dW_xh[:, x[i]] += dtanh[i]
                dW_hh += dtanh.T @ h_prev + L2 * W_hh
                db_h += dtanh.sum(axis=0) + L2 * b_h
                dh = dtanh @ W_hh

            grads = [dW_xh, dW_hh, db_h, dW_hy, db_y]
            # gradient clipping
            norm = math.sqrt(sum(np.sum(g * g) for g in grads))
            if norm > CLIP:
                scale = CLIP / norm
                grads = [g * scale for g in grads]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x524E4E01
    header = struct.pack("<4I", magic, d, H, C)
    body = (W_xh.tobytes() + W_hh.tobytes() + b_h.tobytes() +
            W_hy.tobytes() + b_y.tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: see train.py. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 4L * ((long)H * C + (long)H * H + H + (long)C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_xh = (const float *)(hd + 4);
    const float *W_hh = W_xh + (long)H * C;
    const float *b_h  = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y  = W_hy + (long)C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char out[1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *col = W_xh + (long)xi[step] * H;
            for (int j = 0; j < H; j++) {
                float sum = col[j] + b_h[j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[(long)j * H + k];
                h[j] = tanhf(sum);
            }
        }
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)c * H + j];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        out[0] = best;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```