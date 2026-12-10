```hypothesis
Family: label-gru (GRU with shared embeddings). A 64-unit GRU processes the 16-byte context sequentially, capturing long-range dependencies that fixed-order n-grams miss. The model has ~33k parameters (embedding 65×64, GRU 3×(64²+64²+64), output 64×65) and runs in ~400k instructions/item, well below label-kn's 4.9M. It should exceed label-kn's 0.5157 dev accuracy because the 16-byte context benefits from recurrent state; if dev accuracy ≤ 0.5157 the hypothesis fails.
```

```python
"""label-gru: GRU with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

HIDDEN = 64
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
CLIP = 1.0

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
    class_chars = card["class_chars"]
    vocab_size = card["classes"]          # 65
    ctx_len = card["input"]["bytes"]      # 16

    # byte -> class index mapping
    byte2cls = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte2cls[ord(ch)] = idx

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, ctx_len)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)

    # convert to class indices
    X = byte2cls[X_bytes]
    y = byte2cls[y_bytes]
    assert np.all(X >= 0) and np.all(y >= 0), "unknown byte in training data"

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameter initialization
    scale = math.sqrt(3.0 / HIDDEN)
    emb = rng.uniform(-scale, scale, (vocab_size, HIDDEN)).astype(np.float32)

    # GRU weights: [Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh]
    Wz = rng.uniform(-scale, scale, (HIDDEN, HIDDEN)).astype(np.float32)
    Uz = rng.uniform(-scale, scale, (HIDDEN, HIDDEN)).astype(np.float32)
    bz = np.zeros(HIDDEN, np.float32)
    Wr = rng.uniform(-scale, scale, (HIDDEN, HIDDEN)).astype(np.float32)
    Ur = rng.uniform(-scale, scale, (HIDDEN, HIDDEN)).astype(np.float32)
    br = np.zeros(HIDDEN, np.float32)
    Wh = rng.uniform(-scale, scale, (HIDDEN, HIDDEN)).astype(np.float32)
    Uh = rng.uniform(-scale, scale, (HIDDEN, HIDDEN)).astype(np.float32)
    bh = np.zeros(HIDDEN, np.float32)

    Wo = rng.uniform(-scale, scale, (HIDDEN, vocab_size)).astype(np.float32)
    bo = np.zeros(vocab_size, np.float32)

    params = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wo, bo]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (B, 16)
            yb = y[idx]         # (B,)
            B = x.shape[0]

            # forward
            h = np.zeros((B, HIDDEN), np.float32)
            # store for backward
            xs, zs, rs, h_tildes, hs = [], [], [], [], []
            for step in range(ctx_len):
                x_emb = emb[x[:, step]]                 # (B, H)
                z = sigmoid(x_emb @ Wz + h @ Uz + bz)
                r = sigmoid(x_emb @ Wr + h @ Ur + br)
                h_tilde = np.tanh(x_emb @ Wh + (r * h) @ Uh + bh)
                h_new = (1 - z) * h + z * h_tilde

                xs.append(x_emb); zs.append(z); rs.append(r); h_tildes.append(h_tilde); hs.append(h)
                h = h_new
            hs.append(h)  # final h after last step

            logits = h @ Wo + bo                        # (B, V)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # loss gradient
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # output layer gradients
            grad_Wo = hs[-1].T @ grad_logits
            grad_bo = grad_logits.sum(axis=0)

            # backprop through time
            grad_h_next = grad_logits @ Wo.T            # (B, H)
            grad_Wz = grad_Uz = grad_bz = np.zeros_like(Wz), np.zeros_like(Uz), np.zeros_like(bz)
            grad_Wr = grad_Ur = grad_br = np.zeros_like(Wr), np.zeros_like(Ur), np.zeros_like(br)
            grad_Wh = grad_Uh = grad_bh = np.zeros_like(Wh), np.zeros_like(Uh), np.zeros_like(bh)
            grad_emb = np.zeros_like(emb)

            for step in reversed(range(ctx_len)):
                x_emb = xs[step]
                z = zs[step]; r = rs[step]; h_tilde = h_tildes[step]; h_prev = hs[step]
                h_cur = hs[step+1]

                # dh_cur = grad_h_next + (from next step's h_prev)
                dh = grad_h_next

                # h_cur = (1-z)*h_prev + z*h_tilde
                dz = dh * (h_tilde - h_prev)
                dh_tilde = dh * z
                dh_prev = dh * (1 - z)

                # h_tilde = tanh(x_emb@Wh + (r*h_prev)@Uh + bh)
                dtanh = dh_tilde * (1 - h_tilde**2)
                grad_Wh += x_emb.T @ dtanh
                grad_Uh += (r * h_prev).T @ dtanh
                grad_bh += dtanh.sum(axis=0)
                dx_emb_Wh = dtanh @ Wh.T
                d_rh = dtanh @ Uh.T

                # z = sigmoid(x_emb@Wz + h_prev@Uz + bz)
                dz_sig = dz * z * (1 - z)
                grad_Wz += x_emb.T @ dz_sig
                grad_Uz += h_prev.T @ dz_sig
                grad_bz += dz_sig.sum(axis=0)
                dx_emb_Wz = dz_sig @ Wz.T
                dh_prev_Uz = dz_sig @ Uz.T

                # r = sigmoid(x_emb@Wr + h_prev@Ur + br)
                dr_sig = (d_rh * h_prev) * r * (1 - r)
                grad_Wr += x_emb.T @ dr_sig
                grad_Ur += h_prev.T @ dr_sig
                grad_br += dr_sig.sum(axis=0)
                dx_emb_Wr = dr_sig @ Wr.T
                dh_prev_Ur = dr_sig @ Ur.T

                # accumulate dx_emb and dh_prev
                dx_emb = dx_emb_Wh + dx_emb_Wz + dx_emb_Wr
                grad_emb[x[:, step]] += dx_emb

                dh_prev_total = dh_prev + dh_prev_Uz + dh_prev_Ur + d_rh * r
                grad_h_next = dh_prev_total

            # Adam update
            grads = [grad_emb,
                     grad_Wz, grad_Uz, grad_bz,
                     grad_Wr, grad_Ur, grad_br,
                     grad_Wh, grad_Uh, grad_bh,
                     grad_Wo, grad_bo]

            # gradient clipping
            total_norm = math.sqrt(sum(np.sum(g*g) for g in grads))
            if total_norm > CLIP:
                factor = CLIP / total_norm
                grads = [g * factor for g in grads]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights.bin
    # format: magic, ctx_len, hidden, vocab_size, then all params in order as float32
    magic = 0x47525531  # 'GRU1'
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4i", magic, ctx_len, HIDDEN, vocab_size))
        for p in params:
            f.write(p.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index). */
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wdata = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wdata;
    if (nw < 16 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int ctx_len = hd[1], H = hd[2], V = hd[3];
    if (ctx_len != 16 || H != 64 || V != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    /* expected bytes: 16 ints + (65*64 + 3*(64*64+64*64+64) + 64*65 + 65) floats */
    size_t exp_floats = 65*64 + 3*(64*64+64*64+64) + 64*65 + 65;
    if (nw != 16 + (long)exp_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *p = (float *)(hd + 4);
    float *emb = p; p += 65*64;
    float *Wz = p; p += 64*64;
    float *Uz = p; p += 64*64;
    float *bz = p; p += 64;
    float *Wr = p; p += 64*64;
    float *Ur = p; p += 64*64;
    float *br = p; p += 64;
    float *Wh = p; p += 64*64;
    float *Uh = p; p += 64*64;
    float *bh = p; p += 64;
    float *Wo = p; p += 64*65;
    float *bo = p; p += 65;

    /* byte->class mapping (same as training) */
    int8_t byte2cls[256];
    for (int i = 0; i < 256; i++) byte2cls[i] = -1;
    const char *class_chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 65; i++) byte2cls[(unsigned char)class_chars[i]] = i;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float h[64], x_emb[64], z[64], r[64], h_tilde[64], logits[65];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, sizeof(h));
        for (int step = 0; step < 16; step++) {
            int cls = byte2cls[xi[step]];
            if (cls < 0) cls = 0;  // fallback, should not happen
            const float *e = emb + cls * 64;

            /* x_emb = e */
            for (int j = 0; j < 64; j++) x_emb[j] = e[j];

            /* z = sigmoid(x_emb*Wz + h*Uz + bz) */
            for (int j = 0; j < 64; j++) {
                float sum = bz[j];
                for (int k = 0; k < 64; k++) sum += x_emb[k] * Wz[k*64 + j];
                for (int k = 0; k < 64; k++) sum += h[k] * Uz[k*64 + j];
                z[j] = sigmoidf(sum);
            }

            /* r = sigmoid(x_emb*Wr + h*Ur + br) */
            for (int j = 0; j < 64; j++) {
                float sum = br[j];
                for (int k = 0; k < 64; k++) sum += x_emb[k] * Wr[k*64 + j];
                for (int k = 0; k < 64; k++) sum += h[k] * Ur[k*64 + j];
                r[j] = sigmoidf(sum);
            }

            /* h_tilde = tanh(x_emb*Wh + (r*h)*Uh + bh) */
            for (int j = 0; j < 64; j++) {
                float sum = bh[j];
                for (int k = 0; k < 64; k++) sum += x_emb[k] * Wh[k*64 + j];
                for (int k = 0; k < 64; k++) sum += r[k] * h[k] * Uh[k*64 + j];
                h_tilde[j] = tanhf(sum);
            }

            /* h = (1-z)*h + z*h_tilde */
            for (int j = 0; j < 64; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }

        /* logits = h*Wo + bo */
        for (int c = 0; c < 65; c++) {
            float sum = bo[c];
            for (int j = 0; j < 64; j++) sum += h[j] * Wo[j*65 + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < 65; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```