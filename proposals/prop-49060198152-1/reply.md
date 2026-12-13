```hypothesis
Propose label-gru1: a single-layer GRU with shared byte embeddings (E=64, H=128). GRUs capture sequential dependencies better than n-grams and existing fixed-position table families. Training uses Adam on all 24k sequences (16 steps each). Expect >0.52 dev accuracy, beating label-kn (0.5157). If dev accuracy ≤0.51, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

E = 64          # embedding size
H = 128         # GRU hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # --- parameters ---
    emb = rng.normal(0, 1/math.sqrt(E), (256, E)).astype(np.float32)
    def xavier(fan_in, fan_out):
        return rng.uniform(-math.sqrt(6/(fan_in+fan_out)), math.sqrt(6/(fan_in+fan_out)),
                           (fan_in, fan_out)).astype(np.float32)
    W_z = xavier(E+H, H); b_z = np.zeros(H, np.float32)
    W_r = xavier(E+H, H); b_r = np.zeros(H, np.float32)
    W_h = xavier(E+H, H); b_h = np.zeros(H, np.float32)
    W_out = xavier(H, C); b_out = np.zeros(C, np.float32)

    params = [emb, W_z, b_z, W_r, b_r, W_h, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]                 # (B, 16)
            yb = y[idx]                 # (B,)
            B = len(idx)

            # ---------- forward ----------
            h = np.zeros((B, H), np.float32)
            xs = []      # embeddings per step (B, E)
            hs = [h]     # h_0 ... h_16
            zs, rs, hts = [], [], []

            for step in range(d):
                e = emb[xb[:, step]]                # (B, E)
                xs.append(e)
                hp = hs[-1]
                cat = np.concatenate([hp, e], axis=1)   # (B, E+H)

                z = sigmoid(cat @ W_z + b_z)
                r = sigmoid(cat @ W_r + b_r)
                cat_r = np.concatenate([r * hp, e], axis=1)
                ht = np.tanh(cat_r @ W_h + b_h)
                h = (1 - z) * hp + z * ht

                zs.append(z); rs.append(r); hts.append(ht); hs.append(h)

            logits = hs[-1] @ W_out + b_out          # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # ---------- loss gradient ----------
            g_logits = probs
            g_logits[np.arange(B), yb] -= 1.0
            g_logits /= B

            # ---------- backward ----------
            g_emb = np.zeros_like(emb)
            g_W_z = np.zeros_like(W_z); g_b_z = np.zeros_like(b_z)
            g_W_r = np.zeros_like(W_r); g_b_r = np.zeros_like(b_r)
            g_W_h = np.zeros_like(W_h); g_b_h = np.zeros_like(b_h)
            g_W_out = hs[-1].T @ g_logits + L2 * W_out
            g_b_out = g_logits.sum(axis=0)

            g_h = g_logits @ W_out.T                 # (B, H)

            for step in reversed(range(d)):
                hp = hs[step]
                e  = xs[step]
                z  = zs[step]
                r  = rs[step]
                ht = hts[step]
                cat = np.concatenate([hp, e], axis=1)
                cat_r = np.concatenate([r * hp, e], axis=1)

                # h = (1-z)*hp + z*ht
                g_ht = g_h * z
                g_z  = g_h * (ht - hp)
                g_hp = g_h * (1 - z)

                # ht = tanh(cat_r @ W_h + b_h)
                g_ht_pre = g_ht * (1 - ht**2)
                g_W_h += cat_r.T @ g_ht_pre + L2 * W_h
                g_b_h += g_ht_pre.sum(axis=0)
                g_cat_r = g_ht_pre @ W_h.T

                # cat_r = [r*hp, e]
                g_rhp = g_cat_r[:, :H]
                g_e_ht = g_cat_r[:, H:]
                g_r = (g_rhp * hp).sum(axis=1, keepdims=True)   # (B,1) -> broadcast later
                g_hp += g_rhp * r

                # r = sigmoid(cat @ W_r + b_r)
                g_r_pre = g_r * r * (1 - r)                       # (B, H) via broadcast
                g_W_r += cat.T @ g_r_pre + L2 * W_r
                g_b_r += g_r_pre.sum(axis=0)
                g_cat_r2 = g_r_pre @ W_r.T

                # z = sigmoid(cat @ W_z + b_z)
                g_z_pre = g_z * z * (1 - z)
                g_W_z += cat.T @ g_z_pre + L2 * W_z
                g_b_z += g_z_pre.sum(axis=0)
                g_cat_z = g_z_pre @ W_z.T

                # cat = [hp, e]
                g_hp += g_cat_z[:, :H] + g_cat_r2[:, :H]
                g_e  = g_cat_z[:, H:] + g_cat_r2[:, H:] + g_e_ht

                g_emb[xb[:, step]] += g_e
                g_h = g_hp

            # Adam update
            grads = [g_emb, g_W_z, g_b_z, g_W_r, g_b_r, g_W_h, g_b_h, g_W_out, g_b_out]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * g * g
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # ---------- export ----------
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<4i", magic, E, H, C, d)
    body = (emb.astype("<f4").tobytes() +
            W_z.astype("<f4").tobytes() + b_z.astype("<f4").tobytes() +
            W_r.astype("<f4").tobytes() + b_r.astype("<f4").tobytes() +
            W_h.astype("<f4").tobytes() + b_h.astype("<f4").tobytes() +
            W_out.astype("<f4").tobytes() + b_out.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 4L * (256L*E + 3L*(E+H)*H + 3L*H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *W_z = p; p += (E+H) * H; const float *b_z = p; p += H;
    const float *W_r = p; p += (E+H) * H; const float *b_r = p; p += H;
    const float *W_h = p; p += (E+H) * H; const float *b_h = p; p += H;
    const float *W_out = p; p += H * C;   const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *cat = malloc((E+H) * sizeof(float));
    float *cat_r = malloc((E+H) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            // cat = [h, e]
            memcpy(cat, h, H * sizeof(float));
            memcpy(cat + H, e, E * sizeof(float));
            // z = sigmoid(cat @ W_z + b_z)
            float *z = cat_r; // reuse buffer
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += cat[k2] * W_z[k2 * H + j];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(cat @ W_r + b_r)
            float *r = cat + H + E; // reuse
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += cat[k2] * W_r[k2 * H + j];
                r[j] = sigmoidf(sum);
            }
            // cat_r = [r*h, e]
            for (int j = 0; j < H; j++) cat_r[j] = r[j] * h[j];
            memcpy(cat_r + H, e, E * sizeof(float));
            // ht = tanh(cat_r @ W_h + b_h)
            float *ht = cat; // reuse
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += cat_r[k2] * W_h[k2 * H + j];
                ht[j] = tanhf(sum);
            }
            // h = (1-z)*h + z*ht
            for (int j = 0; j < H; j++) h[j] = (1 - z[j]) * h[j] + z[j] * ht[j];
        }
        // logits = h @ W_out + b_out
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