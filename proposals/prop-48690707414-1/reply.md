```hypothesis
Family: label-gru — a small GRU character LM with byte embeddings (D=128, H=256).
Why: Fixed 16-byte context is a sequence; GRUs capture long-range dependencies better than n-grams
and per-position tables, while staying tiny (~1.3 MB) and fast (16 steps × 2 matvecs/step).
Failure sign: dev accuracy ≤ 0.515 (Kneser-Ney) or >2× label-gbdt latency.
```

```python
"""label-gru: GRU character LM for next-byte prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
D, H = 128, 256
LR, L2, BATCH, EPOCHS = 1e-3, 1e-5, 64, 15
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)
    # init
    scale = lambda fan: math.sqrt(6.0 / fan)
    Emb = (rng.uniform(-1, 1, (256, D)) * scale(256)).astype(np.float32)
    def gru_block(fan_in, fan_hid):
        W = (rng.uniform(-1, 1, (fan_in, H)) * scale(fan_in)).astype(np.float32)
        U = (rng.uniform(-1, 1, (H, H)) * scale(H)).astype(np.float32)
        b = np.zeros(H, np.float32)
        return W, U, b
    Wz, Uz, bz = gru_block(D, H)
    Wr, Ur, br = gru_block(D, H)
    Wh, Uh, bh = gru_block(D, H)
    Wout = (rng.uniform(-1, 1, (H, C)) * scale(H)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [Emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    idxs = np.arange(n)
    for ep in range(EPOCHS):
        rng.shuffle(idxs)
        for s in range(0, n, BATCH):
            bidx = idxs[s:s+BATCH]
            xb, yb = X[bidx], y[bidx]
            bs = len(yb)
            # forward
            h = np.zeros((bs, H), np.float32)
            xs = Emb[xb]  # (bs, 16, D)
            # store for backward
            hs = np.zeros((bs, 16, H), np.float32)
            zs, rs, hts = np.zeros((bs, 16, H)), np.zeros((bs, 16, H)), np.zeros((bs, 16, H))
            for step in range(16):
                x = xs[:, step]
                z = sigmoid(x @ Wz + h @ Uz + bz)
                r = sigmoid(x @ Wr + h @ Ur + br)
                ht = np.tanh(x @ Wh + (r * h) @ Uh + bh)
                h = (1 - z) * h + z * ht
                hs[:, step] = h
                zs[:, step] = z
                rs[:, step] = r
                hts[:, step] = ht
            logits = h @ Wout + bout
            # softmax + cross-entropy grad
            maxl = logits.max(axis=1, keepdims=True)
            expl = np.exp(logits - maxl)
            probs = expl / expl.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs  # dL/dlogits
            # backward
            dWout = hs[:, -1].T @ probs
            dbout = probs.sum(0)
            dh = probs @ Wout.T
            dEmb = np.zeros_like(Emb)
            dWz = dUz = dbz = np.zeros_like(Wz), np.zeros_like(Uz), np.zeros_like(bz)
            dWr = dUr = dbr = np.zeros_like(Wr), np.zeros_like(Ur), np.zeros_like(br)
            dWh = dUh = dbh = np.zeros_like(Wh), np.zeros_like(Uh), np.zeros_like(bh)
            for step in reversed(range(16)):
                h_prev = hs[:, step-1] if step > 0 else np.zeros((bs, H), np.float32)
                x = xs[:, step]
                z, r, ht = zs[:, step], rs[:, step], hts[:, step]
                # dh = dL/dh
                dz = dh * (ht - h_prev) * z * (1 - z)
                dr = dh * z * (1 - ht*ht) * (h_prev @ Uh.T) * r * (1 - r)
                dht = dh * z * (1 - ht*ht)
                # accumulate
                dWz += x.T @ dz
                dUz += h_prev.T @ dz
                dbz += dz.sum(0)
                dWr += x.T @ dr
                dUr += h_prev.T @ dr
                dbr += dr.sum(0)
                dWh += x.T @ dht
                dUh += (r * h_prev).T @ dht
                dbh += dht.sum(0)
                # backprop to x and h_prev
                dx = dz @ Wz.T + dr @ Wr.T + dht @ Wh.T
                dh = dz @ Uz.T + dr @ Ur.T + dht @ Uh.T * r
                dEmb[xb[:, step]] += dx
            # L2
            for p, dp in zip(params[1:], [dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWout, dbout]):
                if p.ndim > 1: dp += L2 * p
            # Adam update
            grads = [dEmb, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWout, dbout]
            # clip global norm
            gn = math.sqrt(sum(np.sum(g*g) for g in grads))
            if gn > CLIP:
                grads = [g * CLIP / gn for g in grads]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights
    magic = 0x47525531  # GRU1
    out = struct.pack("<5i", magic, d, D, H, C)
    out += Emb.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes() + Uz.astype("<f4").tobytes() + bz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes() + Ur.astype("<f4").tobytes() + br.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes() + Uh.astype("<f4").tobytes() + bh.astype("<f4").tobytes()
    out += Wout.astype("<f4").tobytes() + bout.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * GRU with byte embeddings, 16-step unrolled. C11, libc+libm only. */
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wbytes = slurp(argv[1], &nw);
    int32_t *hd = (int32_t*)wbytes;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t exp = 20
        + 256 * D
        + 3 * (D*H + H*H + H)
        + H*C + C;
    if (nw != (long)(exp * 4)) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp*4); return 3; }

    float *p = (float*)(hd + 5);
    float *Emb = p; p += 256 * D;
    float *Wz = p; p += D*H; float *Uz = p; p += H*H; float *bz = p; p += H;
    float *Wr = p; p += D*H; float *Ur = p; p += H*H; float *br = p; p += H;
    float *Wh = p; p += D*H; float *Uh = p; p += H*H; float *bh = p; p += H;
    float *Wout = p; p += H*C; float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *xvec = malloc(D * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *ht = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            uint8_t b = xi[step];
            float *e = Emb + b * D;
            /* x @ Wz + h @ Uz + bz */
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < D; k2++) sum += e[k2] * Wz[k2*H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Uz[k2*H + j];
                z[j] = sigmoidf(sum);
            }
            /* x @ Wr + h @ Ur + br */
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < D; k2++) sum += e[k2] * Wr[k2*H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Ur[k2*H + j];
                r[j] = sigmoidf(sum);
            }
            /* x @ Wh + (r*h) @ Uh + bh */
            for (int j = 0; j < H; j++) tmp[j] = r[j] * h[j];
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < D; k2++) sum += e[k2] * Wh[k2*H + j];
                for (int k2 = 0; k2 < H; k2++) sum += tmp[k2] * Uh[k2*H + j];
                ht[j] = tanhf(sum);
            }
            /* h = (1-z)*h + z*ht */
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * ht[j];
        }
        /* logits = h @ Wout + bout */
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j*C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```