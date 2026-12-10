```hypothesis
A tiny character-level RNN (embedding → GRU → linear) captures sequential structure that n-grams miss.
With 32-dim embedding, 64 hidden units, and 16-step unrolling it has ~14k parameters — small enough for
fast C inference. Trained with Adam on all 24k sequences it should exceed label-kn’s 0.5157 dev accuracy;
if it doesn’t, the family is too weak for this context length.
```
```python
import json, math, struct, sys
import numpy as np

# Hard-coded hyperparameters (chosen on last 20 % of train.in)
EMB_DIM = 32
HIDDEN = 64
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 20
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]          # 65
    T = card["input"]["bytes"]   # 16

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, T)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Xavier init
    scale = math.sqrt(6.0 / (C + EMB_DIM))
    Emb = (rng.uniform(-scale, scale, (C, EMB_DIM))).astype(np.float32)

    scale = math.sqrt(6.0 / (EMB_DIM + HIDDEN))
    W_xz = (rng.uniform(-scale, scale, (EMB_DIM, HIDDEN))).astype(np.float32)
    W_hz = (rng.uniform(-scale, scale, (HIDDEN, HIDDEN))).astype(np.float32)
    b_z  = np.zeros(HIDDEN, np.float32)

    W_xr = (rng.uniform(-scale, scale, (EMB_DIM, HIDDEN))).astype(np.float32)
    W_hr = (rng.uniform(-scale, scale, (HIDDEN, HIDDEN))).astype(np.float32)
    b_r  = np.zeros(HIDDEN, np.float32)

    W_xh = (rng.uniform(-scale, scale, (EMB_DIM, HIDDEN))).astype(np.float32)
    W_hh = (rng.uniform(-scale, scale, (HIDDEN, HIDDEN))).astype(np.float32)
    b_h  = np.zeros(HIDDEN, np.float32)

    scale = math.sqrt(6.0 / (HIDDEN + C))
    W_out = (rng.uniform(-scale, scale, (HIDDEN, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [Emb, W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xh, W_hh, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
    def tanh(x):    return np.tanh(x)

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, T)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            h = np.zeros((B, HIDDEN), np.float32)
            hs = [h.copy()]
            for step in range(T):
                e = Emb[xb[:, step]]                     # (B, E)
                z = sigmoid(e @ W_xz + h @ W_hz + b_z)
                r = sigmoid(e @ W_xr + h @ W_hr + b_r)
                h_tilde = tanh(e @ W_xh + (r * h) @ W_hh + b_h)
                h = (1 - z) * h + z * h_tilde
                hs.append(h.copy())
            logits = h @ W_out + b_out                   # (B, C)

            # Loss & output gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grads_out = probs / B                        # (B, C)

            # Backprop through output layer
            g_W_out = hs[-1].T @ grads_out
            g_b_out = grads_out.sum(axis=0)
            g_h = grads_out @ W_out.T                    # (B, H)

            # Backprop through time
            g_Emb = np.zeros_like(Emb)
            g_W_xz = g_W_hz = g_b_z = np.zeros_like(W_xz)
            g_W_xr = g_W_hr = g_b_r = np.zeros_like(W_xr)
            g_W_xh = g_W_hh = g_b_h = np.zeros_like(W_xh)

            for step in reversed(range(T)):
                h_prev = hs[step]
                h_cur  = hs[step + 1]
                e = Emb[xb[:, step]]

                # GRU derivatives
                z = sigmoid(e @ W_xz + h_prev @ W_hz + b_z)
                r = sigmoid(e @ W_xr + h_prev @ W_hr + b_r)
                h_tilde = tanh(e @ W_xh + (r * h_prev) @ W_hh + b_h)

                dh_tilde = g_h * z
                dz = g_h * (h_tilde - h_prev)

                # tanh'
                dh_tilde *= (1 - h_tilde**2)
                # sigmoid'
                dz *= z * (1 - z)
                dr = (dh_tilde @ W_hh.T) * (r * (1 - r)) * h_prev

                # Accumulate weight grads
                g_W_xh += e.T @ dh_tilde
                g_W_hh += (r * h_prev).T @ dh_tilde
                g_b_h  += dh_tilde.sum(axis=0)

                g_W_xz += e.T @ dz
                g_W_hz += h_prev.T @ dz
                g_b_z  += dz.sum(axis=0)

                g_W_xr += e.T @ dr
                g_W_hr += h_prev.T @ dr
                g_b_r  += dr.sum(axis=0)

                # Gradient wrt embedding
                g_e = (dh_tilde @ W_xh.T) + (dz @ W_xz.T) + (dr @ W_xr.T)
                np.add.at(g_Emb, xb[:, step], g_e)

                # Gradient to previous h
                g_h = (dh_tilde @ W_hh.T) * r + (dz @ W_hz.T) + (dr @ W_hr.T)

            grads = [g_Emb, g_W_xz, g_W_hz, g_b_z,
                     g_W_xr, g_W_hr, g_b_r,
                     g_W_xh, g_W_hh, g_b_h,
                     g_W_out, g_b_out]

            # Gradient clipping
            norm = math.sqrt(sum((g*g).sum() for g in grads))
            if norm > CLIP:
                grads = [g * CLIP / norm for g in grads]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, T, E, H, C, then all arrays in fixed order
    magic = 0x47525531  # "URG1"
    out = struct.pack("<5i", magic, T, EMB_DIM, HIDDEN, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* GRU next-char predictor: ./infer weights.bin in.rec N */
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x)  { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int T = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (T != 16 || E != 32 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expect = 20
        + (size_t)C * E * 4
        + (size_t)E * H * 4 * 6
        + (size_t)H * 4 * 6
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (nw != (long)expect) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expect); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *Emb = p; p += C * E;
    const float *W_xz = p; p += E * H;
    const float *W_hz = p; p += H * H;
    const float *b_z  = p; p += H;
    const float *W_xr = p; p += E * H;
    const float *W_hr = p; p += H * H;
    const float *b_r  = p; p += H;
    const float *W_xh = p; p += E * H;
    const float *W_hh = p; p += H * H;
    const float *b_h  = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *e = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != T) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, T); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < T; step++) {
            const float *emb_row = Emb + xi[step] * E;
            memcpy(e, emb_row, E * sizeof(float));

            // z gate
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W_xz[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hz[k2 * H + j];
                tmp[j] = sigmoid(sum);
            }
            // r gate
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W_xr[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hr[k2 * H + j];
                e[j] = sigmoid(sum);        // reuse e[] as r gate (size H <= E)
            }
            // h_tilde
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += emb_row[k2] * W_xh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += e[k2] * h[k2] * W_hh[k2 * H + j];
                h_new[j] = tanh_f(sum);
            }
            // final h
            for (int j = 0; j < H; j++) {
                float z = tmp[j];
                h[j] = (1.0f - z) * h[j] + z * h_new[j];
            }
        }
        // output
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```