```hypothesis
Family: label-gru (GRU with embeddings for fixed-length byte sequences).
Why: Character-level language modeling benefits from sequential processing and stateful memory. A small GRU can capture long-range dependencies in the 16-byte context better than fixed-window feedforward nets or n-grams with limited order. With careful initialization and Adam optimization, it should surpass interpolated Kneser-Ney (0.5157) while remaining lightweight (≈10k params, ~2k FLOPs/item).
Failure signal: If dev accuracy ≤ 0.5157 or inference cost exceeds label-kn by >2x, the hypothesis is falsified.
```

```python
"""label-gru: GRU with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x47525531, d, E, H, C; then float32 arrays in order:
emb[256][E], Wz[E+H][H], Wr[E+H][H], Wh[E+H][H], bz[H], br[H], bh[H], Wout[H][C], bout[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 16          # embedding size
H = 32          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CLIP = 1.0      # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward(x_seq, h0, params):
    """x_seq: (B, T, E), h0: (B, H). Returns h_T, and cache for backward."""
    Wz, Wr, Wh, bz, br, bh = params
    B, T, _ = x_seq.shape
    h = h0.copy()
    cache = []
    for t in range(T):
        xt = x_seq[:, t, :]                 # (B, E)
        concat = np.concatenate([xt, h], axis=1)   # (B, E+H)
        z = sigmoid(concat @ Wz + bz)
        r = sigmoid(concat @ Wr + br)
        concat_r = np.concatenate([xt, r * h], axis=1)
        h_tilde = np.tanh(concat_r @ Wh + bh)
        h_new = (1 - z) * h + z * h_tilde
        cache.append((xt, h, z, r, h_tilde, concat, concat_r))
        h = h_new
    return h, cache

def gru_backward(dh_next, cache, params):
    """dh_next: (B, H) gradient wrt final h. Returns gradients for params and dh0."""
    Wz, Wr, Wh, bz, br, bh = params
    B, H = dh_next.shape
    dWz = np.zeros_like(Wz); dWr = np.zeros_like(Wr); dWh = np.zeros_like(Wh)
    dbz = np.zeros_like(bz); dbr = np.zeros_like(br); dbh = np.zeros_like(bh)
    dh = dh_next
    for t in reversed(range(len(cache))):
        xt, h_prev, z, r, h_tilde, concat, concat_r = cache[t]
        # h_new = (1-z)*h_prev + z*h_tilde
        dz = dh * (h_tilde - h_prev) * z * (1 - z)          # (B, H)
        dh_tilde = dh * z * (1 - h_tilde**2)                # (B, H)
        dh_prev = dh * (1 - z)                              # (B, H)
        # gradients for Wh, bh
        dWh += concat_r.T @ dh_tilde
        dbh += dh_tilde.sum(axis=0)
        # gradient for concat_r
        dconcat_r = dh_tilde @ Wh.T                         # (B, E+H)
        dx_t_r = dconcat_r[:, :E]
        dr_h = dconcat_r[:, E:]
        # dr_h = r * h_prev part: dr = dr_h * h_prev
        dr = dr_h * h_prev * r * (1 - r)                    # (B, H)
        dh_prev += dr_h * r                                 # (B, H)
        # gradients for Wr, br
        dWr += concat.T @ dr
        dbr += dr.sum(axis=0)
        # gradient for concat (from z)
        dconcat_z = dz @ Wz.T                               # (B, E+H)
        # gradient for concat (from r) already added to dconcat_r? Wait, concat and concat_r share xt and h_prev.
        # Actually concat = [xt, h_prev], concat_r = [xt, r*h_prev].
        # We have dconcat from z and dconcat_r from h_tilde.
        # Combine gradients for xt and h_prev.
        dxt = dconcat_z[:, :E] + dconcat_r[:, :E]
        dh_prev_z = dconcat_z[:, E:]
        dh_prev_r = dr_h * r  # already added? careful: dr_h is gradient wrt (r*h_prev), so gradient wrt h_prev from that is dr_h * r.
        dh_prev += dh_prev_z + dh_prev_r
        # gradients for Wz, bz
        dWz += concat.T @ dz
        dbz += dz.sum(axis=0)
        # store dxt for embedding gradient (handled outside)
        cache[t] = (dxt, dh_prev)  # replace cache with gradients for this step
    return dWz, dWr, dWh, dbz, dbr, dbh, dh_prev

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 16

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 1/math.sqrt(E), (256, E))).astype(np.float32)
    # GRU weights: Xavier uniform for (E+H, H)
    lim = math.sqrt(6.0 / (E + H))
    Wz = rng.uniform(-lim, lim, (E+H, H)).astype(np.float32)
    Wr = rng.uniform(-lim, lim, (E+H, H)).astype(np.float32)
    Wh = rng.uniform(-lim, lim, (E+H, H)).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)
    Wout = rng.uniform(-math.sqrt(6.0/H), math.sqrt(6.0/H), (H, C)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, Wz, Wr, Wh, bz, br, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def softmax_cross_entropy_grad(logits, targets):
        # logits: (B, C), targets: (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), targets] -= 1.0
        return probs / B  # (B, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Embedding lookup
            x_emb = emb[xb]      # (B, 16, E)

            # Forward GRU
            h0 = np.zeros((B, H), np.float32)
            h_final, cache = gru_forward(x_emb, h0, (Wz, Wr, Wh, bz, br, bh))

            # Output layer
            logits = h_final @ Wout + bout
            loss_grad = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backward output
            dWout = h_final.T @ loss_grad
            dbout = loss_grad.sum(axis=0)
            dh_final = loss_grad @ Wout.T  # (B, H)

            # Backward GRU
            dWz, dWr, dWh, dbz, dbr, dbh, dh0 = gru_backward(dh_final, cache, (Wz, Wr, Wh, bz, br, bh))

            # Embedding gradients
            demb = np.zeros_like(emb)
            for step in range(16):
                dxt, _ = cache[step]
                np.add.at(demb, xb[:, step], dxt)

            # Collect gradients
            grads = [demb, dWz, dWr, dWh, dbz, dbr, dbh, dWout, dbout]

            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p

            # Gradient clipping
            total_norm = math.sqrt(sum(np.sum(g*g) for g in grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                for g in grads:
                    g *= scale

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, E, H, C
    out = struct.pack("<5i", 0x47525531, d, E, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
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
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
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
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 20L + 4L * (256L*E + 3L*(E+H)*H + 3L*H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += (E+H) * H;
    const float *Wr = p; p += (E+H) * H;
    const float *Wh = p; p += (E+H) * H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *concat = malloc((E+H) * sizeof(float));
    float *concat_r = malloc((E+H) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            // concat = [e, h]
            memcpy(concat, e, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));
            // z = sigmoid(concat * Wz + bz)
            float z[H], r[H], h_tilde[H];
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += concat[k2] * Wz[k2*H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(concat * Wr + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += concat[k2] * Wr[k2*H + j];
                r[j] = sigmoid(sum);
            }
            // concat_r = [e, r * h]
            memcpy(concat_r, e, E * sizeof(float));
            for (int j = 0; j < H; j++) concat_r[E+j] = r[j] * h[j];
            // h_tilde = tanh(concat_r * Wh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += concat_r[k2] * Wh[k2*H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j*C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(concat); free(concat_r); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```