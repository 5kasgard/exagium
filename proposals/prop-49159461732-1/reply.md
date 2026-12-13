```hypothesis
Family: label-gru (tiny GRU unrolled for 16 context bytes). A 32-dim embedding feeds a 64-unit GRU whose final hidden state predicts the next character. Sequential recurrence captures variable-length dependencies that fixed-window feedforward nets and n-grams miss, while unrolled inference stays fast. If dev accuracy ≤ 0.5157, the model lacks capacity or the data scale favors count-based smoothing over parametric sequence modeling.
```
```python
"""label-gru: tiny GRU for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: Embedding(256,32) -> GRU(32->64, 16 steps unrolled) -> Linear(64->65).
Exported weights: magic 0x47525531, d=16, H=64, C=65, E=32; then float32 arrays in order:
  emb[256*E], W_ir[E*H], W_hr[H*H], b_r[H], W_iz[E*H], W_hz[H*H], b_z[H],
  W_in[E*H], W_hn[H*H], b_n[H], W_out[H*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
EMB_DIM = 32
HIDDEN = 64
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 30
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def dsigmoid(y): return y * (1.0 - y)
def dtanh(y): return 1.0 - y * y

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (256, EMB_DIM))).astype(np.float32)
    def xavier(in_dim, out_dim):
        return (rng.uniform(-1, 1, (in_dim, out_dim)) * math.sqrt(6.0 / (in_dim + out_dim))).astype(np.float32)
    W_ir, W_hr = xavier(EMB_DIM, HIDDEN), xavier(HIDDEN, HIDDEN)
    W_iz, W_hz = xavier(EMB_DIM, HIDDEN), xavier(HIDDEN, HIDDEN)
    W_in, W_hn = xavier(EMB_DIM, HIDDEN), xavier(HIDDEN, HIDDEN)
    b_r = np.zeros(HIDDEN, np.float32)
    b_z = np.zeros(HIDDEN, np.float32)
    b_n = np.zeros(HIDDEN, np.float32)
    W_out = xavier(HIDDEN, C)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_ir, W_hr, b_r, W_iz, W_hz, b_z, W_in, W_hn, b_n, W_out, b_out]
    grads = [np.zeros_like(p) for p in params]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]          # (B, 16)
            yb = y[idx]                # (B,)
            B = len(yb)

            # forward
            h = np.zeros((B, HIDDEN), np.float32)
            # store for backward
            hs = [h.copy()]
            rs, zs, ns = [], [], []
            for step in range(d):
                x = emb[xb[:, step]]               # (B, E)
                r = sigmoid(x @ W_ir + h @ W_hr + b_r)
                z = sigmoid(x @ W_iz + h @ W_hz + b_z)
                n_t = np.tanh(x @ W_in + r * (h @ W_hn) + b_n)
                h = (1 - z) * n_t + z * h
                hs.append(h.copy())
                rs.append(r); zs.append(z); ns.append(n_t)

            logits = h @ W_out + b_out             # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # backward
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # output layer
            grads[10][:] = hs[-1].T @ dlogits + L2 * W_out
            grads[11][:] = dlogits.sum(axis=0)

            dh = dlogits @ W_out.T                 # (B, H)

            # GRU backward through time
            dW_ir = dW_hr = dW_iz = dW_hz = dW_in = dW_hn = 0
            db_r = db_z = db_n = 0
            demb = np.zeros_like(emb)

            for step in reversed(range(d)):
                h_prev = hs[step]
                h_cur = hs[step + 1]
                r, z, n_t = rs[step], zs[step], ns[step]
                x = emb[xb[:, step]]

                dn = dh * (1 - z)
                dz = dh * (h_prev - n_t)
                dr = dn * (h_prev @ W_hn.T)

                dn_raw = dn * dtanh(n_t)
                dz_raw = dz * dsigmoid(z)
                dr_raw = dr * dsigmoid(r)

                # gradients for this step
                dW_in += x.T @ dn_raw
                dW_hn += (r * h_prev).T @ dn_raw
                db_n += dn_raw.sum(axis=0)

                dW_iz += x.T @ dz_raw
                dW_hz += h_prev.T @ dz_raw
                db_z += dz_raw.sum(axis=0)

                dW_ir += x.T @ dr_raw
                dW_hr += h_prev.T @ dr_raw
                db_r += dr_raw.sum(axis=0)

                # propagate to input and previous hidden
                dx = dn_raw @ W_in.T + dz_raw @ W_iz.T + dr_raw @ W_ir.T
                dh = dn_raw * r @ W_hn.T + dz_raw @ W_hz.T + dr_raw @ W_hr.T + dh * z

                # embedding gradient
                np.add.at(demb, xb[:, step], dx)

            # assign grads
            grads[0][:] = demb + L2 * emb
            grads[1][:] = dW_ir + L2 * W_ir
            grads[2][:] = dW_hr + L2 * W_hr
            grads[3][:] = db_r
            grads[4][:] = dW_iz + L2 * W_iz
            grads[5][:] = dW_hz + L2 * W_hz
            grads[6][:] = db_z
            grads[7][:] = dW_in + L2 * W_in
            grads[8][:] = dW_hn + L2 * W_hn
            grads[9][:] = db_n

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x47525531  # 'GRU1'
    out = struct.pack("<5i", magic, d, HIDDEN, C, EMB_DIM)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-gru inference: ./infer weights.bin in.rec N
 * 16-byte context -> GRU(32->64) unrolled 16 steps -> Linear(64->65) -> argmax class.
 * Weights layout: magic, d, H, C, E; then float32 arrays:
 *   emb[256*E], W_ir[E*H], W_hr[H*H], b_r[H], W_iz[E*H], W_hz[H*H], b_z[H],
 *   W_in[E*H], W_hn[H*H], b_n[H], W_out[H*C], b_out[C] */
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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], E = hd[4];
    if (d != 16 || H != 64 || C != 65 || E != 32) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20
        + 256L * E
        + 6L * E * H + 3L * H
        + 3L * H * H
        + H * C + C;
    if (nw != 4L + (long)expected * 4) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *W_ir = p; p += E * H;
    const float *W_hr = p; p += H * H;
    const float *b_r  = p; p += H;
    const float *W_iz = p; p += E * H;
    const float *W_hz = p; p += H * H;
    const float *b_z  = p; p += H;
    const float *W_in = p; p += E * H;
    const float *W_hn = p; p += H * H;
    const float *b_n  = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(H * sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *n_t = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));

            /* r = sigmoid(x W_ir + h W_hr + b_r) */
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * W_ir[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hr[k * H + j];
                r[j] = sigmoid(sum);
            }
            /* z = sigmoid(x W_iz + h W_hz + b_z) */
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * W_iz[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hz[k * H + j];
                z[j] = sigmoid(sum);
            }
            /* n = tanh(x W_in + r * (h W_hn) + b_n) */
            for (int j = 0; j < H; j++) {
                float sum = b_n[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * W_in[k * H + j];
                for (int k = 0; k < H; k++) sum += r[k] * h[k] * W_hn[k * H + j];
                n_t[j] = tanh_f(sum);
            }
            /* h = (1 - z) * n + z * h */
            for (int j = 0; j < H; j++) h_new[j] = (1.0f - z[j]) * n_t[j] + z[j] * h[j];
            float *tmp = h; h = h_new; h_new = tmp;
        }

        /* logits = h W_out + b_out */
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```