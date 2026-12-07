```hypothesis
A small GRU with byte embeddings captures sequential dependencies better than n-grams or bag-of-bytes MLPs.
With 32 hidden units and 16-dim embeddings it should beat Kneser-Ney (0.5157) on this 24k-example task.
If dev accuracy ≤ 0.5157 the hypothesis fails.
```

```python
"""GRU family for next-byte prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Embeds 256 byte values to 16-d, runs a 32-unit GRU
over the 16-byte context, then linear to 65 classes. Adam lr=1e-3, L2=1e-4, batch=64, epochs=12.
Exports: magic 0x47525531, d, emb_dim, hidden, C; then row-major float32 arrays:
  emb[256][emb_dim],
  W_ir, W_iz, W_ih [emb_dim][hidden],
  W_hr, W_hz, W_hh [hidden][hidden],
  b_ir, b_iz, b_ih, b_hr, b_hz, b_hh [hidden],
  W_out[hidden][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

EMB_DIM, HIDDEN, SEED = 16, 32, 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 16
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (256, EMB_DIM))).astype(np.float32)
    W_ir = (rng.normal(0, math.sqrt(2.0 / EMB_DIM), (EMB_DIM, HIDDEN))).astype(np.float32)
    W_iz = (rng.normal(0, math.sqrt(2.0 / EMB_DIM), (EMB_DIM, HIDDEN))).astype(np.float32)
    W_ih = (rng.normal(0, math.sqrt(2.0 / EMB_DIM), (EMB_DIM, HIDDEN))).astype(np.float32)
    W_hr = (rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, HIDDEN))).astype(np.float32)
    W_hz = (rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, HIDDEN))).astype(np.float32)
    W_hh = (rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, HIDDEN))).astype(np.float32)
    b_ir = np.zeros(HIDDEN, np.float32)
    b_iz = np.zeros(HIDDEN, np.float32)
    b_ih = np.zeros(HIDDEN, np.float32)
    b_hr = np.zeros(HIDDEN, np.float32)
    b_hz = np.zeros(HIDDEN, np.float32)
    b_hh = np.zeros(HIDDEN, np.float32)
    W_out = (rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_ir, W_iz, W_ih, W_hr, W_hz, W_hh,
              b_ir, b_iz, b_ih, b_hr, b_hz, b_hh,
              W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)

            # forward
            B = xb.shape[0]
            h = np.zeros((B, HIDDEN), np.float32)
            # store for backward
            xs = xb
            hs = [h.copy()]
            rs, zs, ns = [], [], []
            for step in range(d):
                x_emb = emb[xb[:, step]]          # (B, EMB_DIM)
                r = sigmoid(x_emb @ W_ir + h @ W_hr + b_ir)
                z = sigmoid(x_emb @ W_iz + h @ W_hz + b_iz)
                n_ = np.tanh(x_emb @ W_ih + r * (h @ W_hh) + b_ih)
                h = (1 - z) * n_ + z * h
                hs.append(h.copy())
                rs.append(r)
                zs.append(z)
                ns.append(n_)

            logits = h @ W_out + b_out            # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # backward
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            grad_W_out = hs[-1].T @ grad_logits
            grad_b_out = grad_logits.sum(axis=0)

            grad_h = grad_logits @ W_out.T
            grad_W_ir = grad_W_iz = grad_W_ih = np.zeros_like(W_ir)
            grad_W_hr = grad_W_hz = grad_W_hh = np.zeros_like(W_hr)
            grad_b_ir = grad_b_iz = grad_b_ih = np.zeros_like(b_ir)
            grad_b_hr = grad_b_hz = grad_b_hh = np.zeros_like(b_hr)
            grad_emb = np.zeros_like(emb)

            for step in reversed(range(d)):
                h_prev = hs[step]
                h_cur = hs[step + 1]
                r = rs[step]
                z = zs[step]
                n_ = ns[step]
                x_emb = emb[xb[:, step]]

                # gradients for this step
                grad_n = grad_h * (1 - z)
                grad_z = grad_h * (h_prev - n_)
                grad_r = grad_n * (h_prev @ W_hh)
                grad_h_prev = (grad_n @ W_ih.T) + (grad_z @ W_iz.T) + (grad_r @ W_ir.T) + (grad_h * z)

                # gate derivatives
                dz = grad_z * z * (1 - z)
                dr = grad_r * r * (1 - r)
                dn = grad_n * (1 - n_ * n_)

                # accumulate parameter gradients
                grad_W_ih += x_emb.T @ dn
                grad_b_ih += dn.sum(axis=0)
                grad_W_iz += x_emb.T @ dz
                grad_b_iz += dz.sum(axis=0)
                grad_W_ir += x_emb.T @ dr
                grad_b_ir += dr.sum(axis=0)

                grad_W_hh += (r * h_prev).T @ dn
                grad_b_hh += (dn * r).sum(axis=0)   # b_hh is added after r*h_prev, so same as dn*r
                grad_W_hz += h_prev.T @ dz
                grad_b_hz += dz.sum(axis=0)
                grad_W_hr += h_prev.T @ dr
                grad_b_hr += dr.sum(axis=0)

                # embedding gradient
                grad_x_emb = dn @ W_ih.T + dz @ W_iz.T + dr @ W_ir.T
                np.add.at(grad_emb, xb[:, step], grad_x_emb)

                grad_h = grad_h_prev

            # L2 regularization
            for p, g in zip(params, [grad_emb, grad_W_ir, grad_W_iz, grad_W_ih,
                                     grad_W_hr, grad_W_hz, grad_W_hh,
                                     grad_b_ir, grad_b_iz, grad_b_ih,
                                     grad_b_hr, grad_b_hz, grad_b_hh,
                                     grad_W_out, grad_b_out]):
                if p.ndim == 2:   # weights only
                    g += L2 * p

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params,
                                           [grad_emb, grad_W_ir, grad_W_iz, grad_W_ih,
                                            grad_W_hr, grad_W_hz, grad_W_hh,
                                            grad_b_ir, grad_b_iz, grad_b_ih,
                                            grad_b_hr, grad_b_hz, grad_b_hh,
                                            grad_W_out, grad_b_out])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<5i", 0x47525531, d, EMB_DIM, HIDDEN, C)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* GRU family inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x47525531, d, emb_dim, hidden, C;
 * float32 arrays in row-major order:
 *   emb[256][emb_dim],
 *   W_ir, W_iz, W_ih [emb_dim][hidden],
 *   W_hr, W_hz, W_hh [hidden][hidden],
 *   b_ir, b_iz, b_ih, b_hr, b_hz, b_hh [hidden],
 *   W_out[hidden][C], b_out[C]. */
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

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *w = (float *)slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)w;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], hidden = hd[3], C = hd[4];
    if (d != 16 || C != 65 || emb_dim != 16 || hidden != 32) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 5 +                         /* header ints */
                      256 * emb_dim +             /* emb */
                      3 * emb_dim * hidden +      /* W_ir, W_iz, W_ih */
                      3 * hidden * hidden +       /* W_hr, W_hz, W_hh */
                      6 * hidden +                /* biases */
                      hidden * C + C;             /* out */
    if (nw != (long)expected * 4) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected * 4); return 3; }

    float *p = w + 5;
    float *emb = p; p += 256 * emb_dim;
    float *W_ir = p; p += emb_dim * hidden;
    float *W_iz = p; p += emb_dim * hidden;
    float *W_ih = p; p += emb_dim * hidden;
    float *W_hr = p; p += hidden * hidden;
    float *W_hz = p; p += hidden * hidden;
    float *W_hh = p; p += hidden * hidden;
    float *b_ir = p; p += hidden;
    float *b_iz = p; p += hidden;
    float *b_ih = p; p += hidden;
    float *b_hr = p; p += hidden;
    float *b_hz = p; p += hidden;
    float *b_hh = p; p += hidden;
    float *W_out = p; p += hidden * C;
    float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(hidden, sizeof(float));
    float *x_emb = malloc(emb_dim * sizeof(float));
    float *r = malloc(hidden * sizeof(float));
    float *z = malloc(hidden * sizeof(float));
    float *n_ = malloc(hidden * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, hidden * sizeof(float));
        for (int step = 0; step < d; step++) {
            float *e = emb + xi[step] * emb_dim;
            memcpy(x_emb, e, emb_dim * sizeof(float));

            for (int j = 0; j < hidden; j++) {
                float sum_r = b_ir[j], sum_z = b_iz[j], sum_n = b_ih[j];
                for (int k_ = 0; k_ < emb_dim; k_++) {
                    float w_ir = W_ir[k_ * hidden + j];
                    float w_iz = W_iz[k_ * hidden + j];
                    float w_ih = W_ih[k_ * hidden + j];
                    sum_r += x_emb[k_] * w_ir;
                    sum_z += x_emb[k_] * w_iz;
                    sum_n += x_emb[k_] * w_ih;
                }
                for (int k_ = 0; k_ < hidden; k_++) {
                    float h_k = h[k_];
                    sum_r += h_k * W_hr[k_ * hidden + j];
                    sum_z += h_k * W_hz[k_ * hidden + j];
                    sum_n += h_k * W_hh[k_ * hidden + j] * r[k_]; /* r from previous step */
                }
                r[j] = sigmoid(sum_r);
                z[j] = sigmoid(sum_z);
                n_[j] = tanhf(sum_n);
            }
            for (int j = 0; j < hidden; j++) {
                h[j] = (1.0f - z[j]) * n_[j] + z[j] * h[j];
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < hidden; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```