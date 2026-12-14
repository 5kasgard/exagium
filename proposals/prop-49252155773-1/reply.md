```hypothesis
Family: label-rnn (GRU with embeddings). Character-level language modeling benefits from recurrent state to capture variable-length dependencies within the 16-byte window. A GRU with 32-dim embeddings and 64 hidden units (~31k params) trains fast on 24k sequences; inference processes 16 steps per record. It should beat Kneser-Ney (0.5157) by learning distributed representations and gating. Failure: dev accuracy ≤ 0.51 or inference cost > 2× label-linear.
```

```python
"""label-rnn: GRU character-level language model for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x524E4E01, int32 E,H,C,ctx; then float32 arrays in order:
E[256,E], Wz[E,H], Uz[H,H], bz[H], Wr[E,H], Ur[H,H], br[H], Wh[E,H], Uh[H,H], bh[H], Wout[H,C], bout[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
EMB_DIM = 32
HIDDEN_DIM = 64
LR = 1e-3
L2 = 1e-5
BATCH = 64
MAX_EPOCHS = 50
SAMPLES = 600000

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
    ctx_len = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, ctx_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters (float32)
    E = np.zeros((256, EMB_DIM), np.float32)
    Wz = np.zeros((EMB_DIM, HIDDEN_DIM), np.float32)
    Uz = np.zeros((HIDDEN_DIM, HIDDEN_DIM), np.float32)
    bz = np.zeros(HIDDEN_DIM, np.float32)
    Wr = np.zeros((EMB_DIM, HIDDEN_DIM), np.float32)
    Ur = np.zeros((HIDDEN_DIM, HIDDEN_DIM), np.float32)
    br = np.zeros(HIDDEN_DIM, np.float32)
    Wh = np.zeros((EMB_DIM, HIDDEN_DIM), np.float32)
    Uh = np.zeros((HIDDEN_DIM, HIDDEN_DIM), np.float32)
    bh = np.zeros(HIDDEN_DIM, np.float32)
    Wout = np.zeros((HIDDEN_DIM, C), np.float32)
    bout = np.zeros(C, np.float32)

    # Xavier initialization
    scale = math.sqrt(6.0 / (EMB_DIM + HIDDEN_DIM))
    for arr in [Wz, Wr, Wh]:
        arr[:] = rng.uniform(-scale, scale, arr.shape).astype(np.float32)
    for arr in [Uz, Ur, Uh]:
        arr[:] = rng.uniform(-scale, scale, arr.shape).astype(np.float32)
    scale_out = math.sqrt(6.0 / (HIDDEN_DIM + C))
    Wout[:] = rng.uniform(-scale_out, scale_out, Wout.shape).astype(np.float32)
    E[:] = rng.uniform(-0.1, 0.1, E.shape).astype(np.float32)

    params = [E, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass storage
            h = np.zeros((B, HIDDEN_DIM), np.float32)
            hs = [h.copy()]
            es = []
            zs, rs, h_tildes = [], [], []
            for step in range(ctx_len):
                e = E[xb[:, step]]                # (B, EMB_DIM)
                es.append(e)
                a_z = e @ Wz + h @ Uz + bz
                z = sigmoid(a_z)
                a_r = e @ Wr + h @ Ur + br
                r = sigmoid(a_r)
                a_h = e @ Wh + (r * h) @ Uh + bh
                h_tilde = np.tanh(a_h)
                h = (1 - z) * h + z * h_tilde
                hs.append(h.copy())
                zs.append(z)
                rs.append(r)
                h_tildes.append(h_tilde)

            logits = h @ Wout + bout               # (B, C)
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)   # (B, C)

            # Gradients
            grads = [np.zeros_like(p) for p in params]
            # Output layer
            grads[10] = hs[-1].T @ grad_logits + L2 * Wout
            grads[11] = grad_logits.sum(axis=0)

            # Backprop through time
            dh_next = grad_logits @ Wout.T           # (B, H)
            for step in reversed(range(ctx_len)):
                h_prev = hs[step]
                h_cur = hs[step+1]
                z = zs[step]
                r = rs[step]
                h_tilde = h_tildes[step]
                e = es[step]

                # dh_cur = dh_next (from next step) + (if step==ctx_len-1 already in dh_next)
                dh = dh_next

                # h = (1-z)*h_prev + z*h_tilde
                dz = dh * (h_tilde - h_prev)
                dh_tilde = dh * z
                dh_prev = dh * (1 - z)

                # z = sigmoid(a_z)
                da_z = dz * z * (1 - z)
                # r = sigmoid(a_r)
                # h_tilde = tanh(a_h)
                da_h = dh_tilde * (1 - h_tilde * h_tilde)

                # a_z = e @ Wz + h_prev @ Uz + bz
                grads[1] += e.T @ da_z + L2 * Wz
                grads[2] += h_prev.T @ da_z + L2 * Uz
                grads[3] += da_z.sum(axis=0)

                # a_r = e @ Wr + h_prev @ Ur + br
                da_r = (dh_prev @ Uh.T) * r * (1 - r) * h_prev? Wait, need to compute properly.
                # Actually, a_h = e @ Wh + (r * h_prev) @ Uh + bh
                # So gradient wrt r: da_h @ Uh.T * h_prev
                # Then da_r = (da_h @ Uh.T * h_prev) * r * (1 - r)
                # And gradient wrt h_prev from a_h: da_h @ Uh.T * r
                # Let's recompute carefully.

                # We have:
                # a_z = e Wz + h_prev Uz + bz
                # a_r = e Wr + h_prev Ur + br
                # a_h = e Wh + (r * h_prev) Uh + bh
                # z = sigmoid(a_z)
                # r = sigmoid(a_r)
                # h_tilde = tanh(a_h)
                # h = (1-z) h_prev + z h_tilde

                # Upstream gradients: dh (dL/dh), which is dh_next for this step.
                # We already computed:
                # dz = dh * (h_tilde - h_prev)
                # dh_tilde = dh * z
                # dh_prev = dh * (1 - z)   (this is partial from the direct path)

                # Now backprop through h_tilde:
                da_h = dh_tilde * (1 - h_tilde**2)

                # Backprop through z:
                da_z = dz * z * (1 - z)

                # Backprop through r (via a_h):
                # a_h depends on r through (r * h_prev)
                d_r_mul_h = da_h @ Uh.T          # (B, H)
                dr = d_r_mul_h * h_prev
                da_r = dr * r * (1 - r)

                # Backprop through h_prev from a_h:
                dh_prev_from_ah = d_r_mul_h * r  # (B, H)

                # Total dh_prev
                dh_prev += dh_prev_from_ah

                # Backprop through a_z, a_r, a_h to parameters
                grads[1] += e.T @ da_z + L2 * Wz
                grads[2] += h_prev.T @ da_z + L2 * Uz
                grads[3] += da_z.sum(axis=0)

                grads[4] += e.T @ da_r + L2 * Wr
                grads[5] += h_prev.T @ da_r + L2 * Ur
                grads[6] += da_r.sum(axis=0)

                grads[7] += e.T @ da_h + L2 * Wh
                grads[8] += (r * h_prev).T @ da_h + L2 * Uh
                grads[9] += da_h.sum(axis=0)

                # Backprop to embedding
                de = da_z @ Wz.T + da_r @ Wr.T + da_h @ Wh.T
                grads[0][xb[:, step]] += de

                dh_next = dh_prev

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x524E4E01
    header = struct.pack("<5i", magic, EMB_DIM, HIDDEN_DIM, C, ctx_len)
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: GRU with embeddings. ./infer weights.bin in.rec N */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], ctx = hd[4];
    if (C < 1 || C > 256 || ctx != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (256L*E + 3L*E*H + 3L*H*H + 3L*H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *Emb = p; p += 256 * E;
    const float *Wz = p; p += E * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += E * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += E * H;
    const float *Uh = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *e = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != ctx) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ctx); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < ctx; step++) {
            const float *emb_row = Emb + xi[step] * E;
            memcpy(e, emb_row, E * sizeof(float));
            // z = sigmoid(e Wz + h Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < E; k++) sum += e[k] * Wz[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Uz[k * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(e Wr + h Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < E; k++) sum += e[k] * Wr[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Ur[k * H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(e Wh + (r*h) Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < E; k++) sum += e[k] * Wh[k * H + j];
                for (int k = 0; k < H; k++) sum += r[k] * h[k] * Uh[k * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) {
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h Wout + bout
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```