```hypothesis
Family: label-gru (gated recurrent unit over 16-byte context).
Why: A GRU processes the context sequentially with learned gating, capturing variable-length dependencies better than fixed n-grams. It shares parameters across positions, giving more capacity than a feedforward net of similar size. This should beat interpolated Kneser-Ney (0.5157) on dev.
Failure: If dev accuracy ≤ 0.5157, the GRU does not surpass the n-gram baseline.
```

```python
"""GRU family for next-character prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: byte embedding (256->E) -> GRU (E->H) -> linear (H->C). Trained with Adam, L2, cross-entropy.
Exported as flat float32 arrays: magic 0x47525531, E, H, C, d; then embedding, W_ir, W_hr, W_iz, W_hz, W_ih, W_hh,
b_ir, b_hr, b_iz, b_hz, b_ih, b_hh, W_out, b_out."""
import json, math, struct, sys

import numpy as np

SEED = 1
E = 64          # embedding dimension
H = 128         # GRU hidden size
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 50
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8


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
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # --- parameter initialization ---
    scale = math.sqrt(3.0 / 256)
    E_emb = rng.uniform(-scale, scale, (256, E)).astype(np.float32)

    def init_weight(fan_in, fan_out):
        scale = math.sqrt(6.0 / (fan_in + fan_out))
        return rng.uniform(-scale, scale, (fan_in, fan_out)).astype(np.float32)

    W_ir = init_weight(E, H)
    W_hr = init_weight(H, H)
    W_iz = init_weight(E, H)
    W_hz = init_weight(H, H)
    W_ih = init_weight(E, H)
    W_hh = init_weight(H, H)

    b_ir = np.zeros(H, np.float32)
    b_hr = np.zeros(H, np.float32)
    b_iz = np.zeros(H, np.float32)
    b_hz = np.zeros(H, np.float32)
    b_ih = np.zeros(H, np.float32)
    b_hh = np.zeros(H, np.float32)

    W_out = init_weight(H, C)
    b_out = np.zeros(C, np.float32)

    params = [E_emb, W_ir, W_hr, W_iz, W_hz, W_ih, W_hh,
              b_ir, b_hr, b_iz, b_hz, b_ih, b_hh,
              W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_bytes[idx]
            y_batch = y[idx]
            B = len(idx)

            # forward
            h = np.zeros((B, H), np.float32)
            h_seq = np.zeros((B, d + 1, H), np.float32)
            r_seq = np.zeros((B, d, H), np.float32)
            z_seq = np.zeros((B, d, H), np.float32)
            n_seq = np.zeros((B, d, H), np.float32)
            x_seq = np.zeros((B, d, E), np.float32)

            h_seq[:, 0] = h
            for step in range(d):
                x_t = E_emb[X_batch[:, step]]
                x_seq[:, step] = x_t
                a_r = x_t @ W_ir + h @ W_hr + b_ir + b_hr
                r_t = sigmoid(a_r)
                a_z = x_t @ W_iz + h @ W_hz + b_iz + b_hz
                z_t = sigmoid(a_z)
                a_n = x_t @ W_ih + r_t * (h @ W_hh) + b_ih + b_hh
                n_t = np.tanh(a_n)
                h = (1 - z_t) * n_t + z_t * h
                r_seq[:, step] = r_t
                z_seq[:, step] = z_t
                n_seq[:, step] = n_t
                h_seq[:, step + 1] = h

            logits = h @ W_out + b_out
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), y_batch]).mean()

            # backward
            dlogits = probs
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            dW_out = h.T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh_next = dlogits @ W_out.T

            dE_emb = np.zeros_like(E_emb)
            dW_ir = np.zeros_like(W_ir)
            dW_hr = np.zeros_like(W_hr)
            dW_iz = np.zeros_like(W_iz)
            dW_hz = np.zeros_like(W_hz)
            dW_ih = np.zeros_like(W_ih)
            dW_hh = np.zeros_like(W_hh)
            db_ir = np.zeros_like(b_ir)
            db_hr = np.zeros_like(b_hr)
            db_iz = np.zeros_like(b_iz)
            db_hz = np.zeros_like(b_hz)
            db_ih = np.zeros_like(b_ih)
            db_hh = np.zeros_like(b_hh)

            for step in reversed(range(d)):
                h_t = h_seq[:, step + 1]
                h_prev = h_seq[:, step]
                r_t = r_seq[:, step]
                z_t = z_seq[:, step]
                n_t = n_seq[:, step]
                x_t = x_seq[:, step]
                dh_t = dh_next

                dn_t = dh_t * (1 - z_t)
                dz_t = dh_t * (h_prev - n_t)

                da_n = dn_t * (1 - n_t * n_t)
                dW_ih += x_t.T @ da_n
                db_ih += da_n.sum(axis=0)
                db_hh += da_n.sum(axis=0)

                u = h_prev @ W_hh
                dr_t_part = da_n * u
                du = da_n * r_t
                dW_hh += h_prev.T @ du
                dh_prev_from_n = du @ W_hh.T

                dr_t = dr_t_part * r_t * (1 - r_t)
                dW_ir += x_t.T @ dr_t
                dW_hr += h_prev.T @ dr_t
                db_ir += dr_t.sum(axis=0)
                db_hr += dr_t.sum(axis=0)
                dh_prev_from_r = dr_t @ W_hr.T

                dz_t = dz_t * z_t * (1 - z_t)
                dW_iz += x_t.T @ dz_t
                dW_hz += h_prev.T @ dz_t
                db_iz += dz_t.sum(axis=0)
                db_hz += dz_t.sum(axis=0)
                dh_prev_from_z = dz_t @ W_hz.T

                dh_prev_from_h = dh_t * z_t
                dh_prev = dh_prev_from_n + dh_prev_from_r + dh_prev_from_z + dh_prev_from_h

                dx_t = da_n @ W_ih.T + dr_t @ W_ir.T + dz_t @ W_iz.T
                np.add.at(dE_emb, X_batch[:, step], dx_t)

                dh_next = dh_prev

            grads = [dE_emb, dW_ir, dW_hr, dW_iz, dW_hz, dW_ih, dW_hh,
                     db_ir, db_hr, db_iz, db_hz, db_ih, db_hh,
                     dW_out, db_out]

            for p, gr in zip(params, grads):
                gr += L2 * p

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # write weights
    magic = 0x47525531  # 'GRU1'
    header = struct.pack("<5i", magic, E, H, C, d)
    flat = [E_emb.ravel(), W_ir.ravel(), W_hr.ravel(), W_iz.ravel(), W_hz.ravel(),
            W_ih.ravel(), W_hh.ravel(),
            b_ir.ravel(), b_hr.ravel(), b_iz.ravel(), b_hz.ravel(),
            b_ih.ravel(), b_hh.ravel(),
            W_out.ravel(), b_out.ravel()]
    data = header + b"".join(arr.astype("<f4").tobytes() for arr in flat)
    open(sys.argv[4], "wb").write(data)


if __name__ == "__main__":
    main()
```

```c
/* GRU inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }

    size_t nfloats = 256*E + 3*E*H + 3*H*H + 6*H + H*C + C;
    if (nw != 20 + (long)nfloats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wbuf + 20);
    const float *emb = p; p += 256*E;
    const float *W_ir = p; p += E*H;
    const float *W_hr = p; p += H*H;
    const float *W_iz = p; p += E*H;
    const float *W_hz = p; p += H*H;
    const float *W_ih = p; p += E*H;
    const float *W_hh = p; p += H*H;
    const float *b_ir = p; p += H;
    const float *b_hr = p; p += H;
    const float *b_iz = p; p += H;
    const float *b_hz = p; p += H;
    const float *b_ih = p; p += H;
    const float *b_hh = p; p += H;
    const float *W_out = p; p += H*C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *n_gate = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;

            // a_r = e @ W_ir + h @ W_hr + b_ir + b_hr
            for (int j = 0; j < H; j++) {
                float sum = b_ir[j] + b_hr[j];
                for (int ii = 0; ii < E; ii++) sum += e[ii] * W_ir[ii*H + j];
                for (int kk = 0; kk < H; kk++) sum += h[kk] * W_hr[kk*H + j];
                r[j] = sigmoidf(sum);
            }

            // a_z = e @ W_iz + h @ W_hz + b_iz + b_hz
            for (int j = 0; j < H; j++) {
                float sum = b_iz[j] + b_hz[j];
                for (int ii = 0; ii < E; ii++) sum += e[ii] * W_iz[ii*H + j];
                for (int kk = 0; kk < H; kk++) sum += h[kk] * W_hz[kk*H + j];
                z[j] = sigmoidf(sum);
            }

            // a_n = e @ W_ih + r * (h @ W_hh) + b_ih + b_hh
            for (int j = 0; j < H; j++) tmp[j] = 0.0f;
            for (int kk = 0; kk < H; kk++) {
                float hk = h[kk];
                for (int j = 0; j < H; j++) tmp[j] += hk * W_hh[kk*H + j];
            }
            for (int j = 0; j < H; j++) {
                float sum = b_ih[j] + b_hh[j];
                for (int ii = 0; ii < E; ii++) sum += e[ii] * W_ih[ii*H + j];
                sum += r[j] * tmp[j];
                n_gate[j] = tanhf(sum);
            }

            // h_new = (1-z)*n + z*h
            for (int j = 0; j < H; j++) {
                h_new[j] = (1.0f - z[j]) * n_gate[j] + z[j] * h[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        // logits = h @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j*C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```