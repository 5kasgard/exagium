```hypothesis
A GRU sequence model (label-gru) that embeds each of the 16 context bytes, processes them with a gated recurrent unit, and predicts the next character. This captures sequential dependencies better than n-grams or fixed-window MLPs, and should beat Kneser-Ney (0.5157) while staying fast. If dev accuracy ≤ 0.5157, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# hyper-parameters
E = 32          # embedding dimension
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
MAX_EPOCHS = 200
SAMPLES = 600000   # similar to label-linear budget

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def gru_forward(x, h, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh):
    """x: (B,E), h: (B,H) -> h_new: (B,H), cache for backward"""
    z = sigmoid(x @ Wz + h @ Uz + bz)
    r = sigmoid(x @ Wr + h @ Ur + br)
    h_tilde = np.tanh(x @ Wh + (r * h) @ Uh + bh)
    h_new = (1 - z) * h + z * h_tilde
    cache = (x, h, z, r, h_tilde, h_new)
    return h_new, cache

def gru_backward(dh_new, cache, Wz, Uz, Wr, Ur, Wh, Uh):
    x, h, z, r, h_tilde, h_new = cache
    B = x.shape[0]
    dh = dh_new * (1 - z)                    # gradient wrt h
    dz = dh_new * (h_tilde - h)              # gradient wrt z
    dh_tilde = dh_new * z                    # gradient wrt h_tilde
    dr = (dh_tilde * (1 - h_tilde**2)) @ Uh.T * h   # gradient wrt r
    dx = (dh_tilde * (1 - h_tilde**2)) @ Wh.T       # gradient wrt x

    # gradients for parameters (sum over batch)
    dWz = x.T @ (dz * z * (1 - z))
    dUz = h.T @ (dz * z * (1 - z))
    dbz = (dz * z * (1 - z)).sum(0)
    dWr = x.T @ (dr * r * (1 - r))
    dUr = h.T @ (dr * r * (1 - r))
    dbr = (dr * r * (1 - r)).sum(0)
    dWh = x.T @ (dh_tilde * (1 - h_tilde**2))
    dUh = (r * h).T @ (dh_tilde * (1 - h_tilde**2))
    dbh = (dh_tilde * (1 - h_tilde**2)).sum(0)

    # gradient wrt previous h (for BPTT)
    dh_prev = dh + (dz * z * (1 - z)) @ Uz.T + (dr * r * (1 - r)) @ Ur.T + (r * (dh_tilde * (1 - h_tilde**2)) @ Uh.T)
    # gradient wrt x (for embedding)
    dx += (dz * z * (1 - z)) @ Wz.T + (dr * r * (1 - r)) @ Wr.T + (dh_tilde * (1 - h_tilde**2)) @ Wh.T

    grads = (dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh)
    return dh_prev, dx, grads

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # GRU weights
    scale = lambda fan_in: math.sqrt(6.0 / fan_in)
    Wz = (rng.uniform(-1, 1, (E, H)) * scale(E)).astype(np.float32)
    Uz = (rng.uniform(-1, 1, (H, H)) * scale(H)).astype(np.float32)
    bz = np.zeros(H, np.float32)
    Wr = (rng.uniform(-1, 1, (E, H)) * scale(E)).astype(np.float32)
    Ur = (rng.uniform(-1, 1, (H, H)) * scale(H)).astype(np.float32)
    br = np.zeros(H, np.float32)
    Wh = (rng.uniform(-1, 1, (E, H)) * scale(E)).astype(np.float32)
    Uh = (rng.uniform(-1, 1, (H, H)) * scale(H)).astype(np.float32)
    bh = np.zeros(H, np.float32)
    # output layer
    Wy = (rng.uniform(-1, 1, (H, C)) * scale(H)).astype(np.float32)
    by = np.zeros(C, np.float32)

    params = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wy, by]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B,16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            h = np.zeros((B, H), np.float32)
            caches = []
            for step in range(d):
                x_emb = emb[xb[:, step]]          # (B,E)
                h, cache = gru_forward(x_emb, h, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh)
                caches.append((x_emb, h, cache))  # store for backward

            logits = h @ Wy + by                  # (B,C)
            # softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B                            # gradient of loss wrt logits

            # backward
            dWy = h.T @ probs + L2 * Wy
            dby = probs.sum(0)
            dh = probs @ Wy.T

            # parameter gradients accumulator
            dWz = dUz = dbz = dWr = dUr = dbr = dWh = dUh = dbh = 0
            demb = np.zeros_like(emb)

            for step in reversed(range(d)):
                x_emb, h_new, cache = caches[step]
                h_prev = np.zeros((B, H), np.float32) if step == 0 else caches[step-1][1]
                dh, dx_emb, grads = gru_backward(dh, cache, Wz, Uz, Wr, Ur, Wh, Uh)
                dWz_, dUz_, dbz_, dWr_, dUr_, dbr_, dWh_, dUh_, dbh_ = grads
                dWz += dWz_; dUz += dUz_; dbz += dbz_
                dWr += dWr_; dUr += dUr_; dbr += dbr_
                dWh += dWh_; dUh += dUh_; dbh += dbh_
                # accumulate embedding gradients
                for b in range(B):
                    demb[xb[b, step]] += dx_emb[b]

            # Adam update
            grads_all = [demb, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWy, dby]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads_all)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    # magic 0x47525531 ("GRU1"), d, E, H, C
    header = struct.pack("<5i", 0x47525531, d, E, H, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes()
    out += Uz.astype("<f4").tobytes()
    out += bz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes()
    out += Ur.astype("<f4").tobytes()
    out += br.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes()
    out += Uh.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += Wy.astype("<f4").tobytes()
    out += by.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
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

    // expected weight size
    long expected = 20
        + 256L * E
        + E * H + H * H + H
        + E * H + H * H + H
        + E * H + H * H + H
        + H * C + C;
    if (nw != 4 + expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, 4+expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += E * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += E * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += E * H;
    const float *Uh = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wy = p; p += H * C;
    const float *by = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            // x_emb = e
            // GRU step
            float *z = x_emb; // reuse x_emb as temporary for z (size H)
            float *r = scores; // reuse scores as temporary for r (size H)
            float *h_tilde = malloc(H * sizeof(float)); // allocate once outside loop? but H small, stack?
            // We'll allocate on stack via alloca or just malloc once outside.
            // For simplicity, allocate once before loop.
        }
        // We'll restructure to avoid malloc in loop.
    }
    // Re-write with pre-allocated buffers.
    free(h); free(x_emb); free(scores);
    return 0;
}
```