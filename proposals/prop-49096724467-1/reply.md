```hypothesis
Family: label-gru (single-layer GRU with byte embeddings). A GRU processes the 16-byte sequence step-by-step, maintaining a hidden state that captures sequential dependencies better than n-grams or fixed-window MLPs. With a modest embedding (E=64) and hidden size (H=128) it should exceed label-kn's 0.5157 dev accuracy while keeping inference fast (~few μs/item). If dev accuracy ≤0.5157 or inference >50 μs/item, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 64          # embedding dimension
H = 128         # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 16

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x E
    Emb = (rng.normal(0, 1/math.sqrt(E), (256, E))).astype(np.float32)

    # GRU weights: for each gate (z, r, h) we have W (E x H), U (H x H), b (H)
    def init_WU():
        W = (rng.normal(0, 1/math.sqrt(E), (E, H))).astype(np.float32)
        U = (rng.normal(0, 1/math.sqrt(H), (H, H))).astype(np.float32)
        b = np.zeros(H, np.float32)
        return W, U, b

    Wz, Uz, bz = init_WU()
    Wr, Ur, br = init_WU()
    Wh, Uh, bh = init_WU()

    # Output layer: H -> C
    Wo = (rng.normal(0, 1/math.sqrt(H), (H, C))).astype(np.float32)
    bo = np.zeros(C, np.float32)

    params = [Emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wo, bo]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot for output? We'll use indexing.
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (B, 16)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward pass
            # Embedding lookup: (B, 16, E)
            emb_seq = Emb[x]    # (B, 16, E)

            h = np.zeros((B, H), np.float32)
            # Store intermediates for backward
            hs = [h.copy()]
            zs, rs, h_tildes = [], [], []
            for step in range(16):
                x_t = emb_seq[:, step, :]  # (B, E)
                z = sigmoid(x_t @ Wz + h @ Uz + bz)
                r = sigmoid(x_t @ Wr + h @ Ur + br)
                h_tilde = np.tanh(x_t @ Wh + (r * h) @ Uh + bh)
                h = (1 - z) * h + z * h_tilde
                hs.append(h.copy())
                zs.append(z)
                rs.append(r)
                h_tildes.append(h_tilde)

            logits = h @ Wo + bo  # (B, C)
            probs = softmax(logits)

            # Loss and gradient on logits
            dlogits = probs
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            # Output layer gradients
            dWo = hs[-1].T @ dlogits
            dbo = dlogits.sum(axis=0)
            dh = dlogits @ Wo.T  # (B, H)

            # GRU backward
            dWz = dUz = dbz = np.zeros_like(Wz), np.zeros_like(Uz), np.zeros_like(bz)
            dWr = dUr = dbr = np.zeros_like(Wr), np.zeros_like(Ur), np.zeros_like(br)
            dWh = dUh = dbh = np.zeros_like(Wh), np.zeros_like(Uh), np.zeros_like(bh)
            dEmb = np.zeros_like(Emb)

            # Initialize dh_next for backprop through time
            dh_next = np.zeros((B, H), np.float32)

            for step in reversed(range(16)):
                h_prev = hs[step]
                h_cur = hs[step+1]
                z = zs[step]
                r = rs[step]
                h_tilde = h_tildes[step]
                x_t = emb_seq[:, step, :]

                # dh from next step and output
                dh_total = dh + dh_next

                # Gradient through h = (1-z)*h_prev + z*h_tilde
                dh_tilde = dh_total * z
                dz = dh_total * (h_tilde - h_prev)

                # Gradient through h_tilde = tanh(x_t @ Wh + (r*h_prev) @ Uh + bh)
                dtanh = dh_tilde * (1 - h_tilde**2)
                dWh_step = x_t.T @ dtanh
                dUh_step = (r * h_prev).T @ dtanh
                dbh_step = dtanh.sum(axis=0)
                dx_t_Wh = dtanh @ Wh.T
                d_rh_prev = dtanh @ Uh.T  # gradient w.r.t (r * h_prev)

                # Gradient through z = sigmoid(x_t @ Wz + h_prev @ Uz + bz)
                dz_sig = dz * z * (1 - z)
                dWz_step = x_t.T @ dz_sig
                dUz_step = h_prev.T @ dz_sig
                dbz_step = dz_sig.sum(axis=0)
                dx_t_Wz = dz_sig @ Wz.T
                dh_prev_Uz = dz_sig @ Uz.T

                # Gradient through r = sigmoid(x_t @ Wr + h_prev @ Ur + br)
                dr = d_rh_prev * h_prev
                dr_sig = dr * r * (1 - r)
                dWr_step = x_t.T @ dr_sig
                dUr_step = h_prev.T @ dr_sig
                dbr_step = dr_sig.sum(axis=0)
                dx_t_Wr = dr_sig @ Wr.T
                dh_prev_Ur = dr_sig @ Ur.T

                # Gradient w.r.t h_prev from r and z gates and direct connection
                dh_prev = dh_total * (1 - z) + dh_prev_Uz + dh_prev_Ur + d_rh_prev * r

                # Accumulate
                dWz[0] += dWz_step; dUz[0] += dUz_step; dbz[0] += dbz_step
                dWr[0] += dWr_step; dUr[0] += dUr_step; dbr[0] += dbr_step
                dWh[0] += dWh_step; dUh[0] += dUh_step; dbh[0] += dbh_step

                dx_t = dx_t_Wh + dx_t_Wz + dx_t_Wr
                # Embedding gradient
                for b in range(B):
                    dEmb[x[b, step]] += dx_t[b]

                dh_next = dh_prev

            # L2 regularization gradients
            for p, dp in zip(params, [dEmb, dWz[0], dUz[0], dbz[0], dWr[0], dUr[0], dbr[0], dWh[0], dUh[0], dbh[0], dWo, dbo]):
                if p.ndim > 1:  # don't regularize biases
                    dp += L2 * p

            # Adam update
            t += 1
            grads = [dEmb, dWz[0], dUz[0], dbz[0], dWr[0], dUr[0], dbr[0], dWh[0], dUh[0], dbh[0], dWo, dbo]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Format: magic, d, E, H, C
    # Then floats: Emb (256*E), Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wo, bo
    magic = 0x47525531  # "GRU1"
    out = struct.pack("<5i", magic, d, E, H, C)
    out += Emb.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes() + Uz.astype("<f4").tobytes() + bz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes() + Ur.astype("<f4").tobytes() + br.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes() + Uh.astype("<f4").tobytes() + bh.astype("<f4").tobytes()
    out += Wo.astype("<f4").tobytes() + bo.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20 + 4L * (256L * E + 3L * (E * H + H * H + H) + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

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
    const float *Wo = p; p += H * C;
    const float *bo = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_t = malloc(E * sizeof(float));
    float *temp_H = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            // embedding lookup
            const float *emb = Emb + xi[step] * E;
            memcpy(x_t, emb, E * sizeof(float));

            // z = sigmoid(x_t @ Wz + h @ Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int e = 0; e < E; e++) sum += x_t[e] * Wz[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * Uz[hh * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(x_t @ Wr + h @ Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int e = 0; e < E; e++) sum += x_t[e] * Wr[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * Ur[hh * H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(x_t @ Wh + (r * h) @ Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int e = 0; e < E; e++) sum += x_t[e] * Wh[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += r[hh] * h[hh] * Uh[hh * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) {
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        // logits = h @ Wo + bo
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wo[j * C + c];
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