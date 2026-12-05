```hypothesis
Family: label-tinygru — a minimal GRU (32 hidden units, 8-dim byte embeddings) processing the 16-byte context sequentially.
Why it should beat label-kn: GRUs naturally model variable-order sequential dependencies with learned smoothing, while Kneser-Ney is limited to fixed-order n-grams; shared embeddings generalize across graphonomically similar characters (e.g., 'a'/'b', 'A'/'a'); the tiny size (~8K params) keeps CPU inference fast.
Failure signal: dev accuracy ≤ 0.5157 (Kneser-Ney) or instructions/item > 2× label-linear (~15k Ir/item).
```

```python
"""label-tinygru: minimal GRU for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format (little-endian):
  int32 magic=0x47525531, d=16, H=32, E=8, C=65
  float32 emb[256*E]
  float32 W_xz[E*H], W_hz[H*H], b_z[H]
  float32 W_xr[E*H], W_hr[H*H], b_r[H]
  float32 W_xh[E*H], W_hh[H*H], b_h[H]
  float32 W_out[H*C], b_out[C]"""
import json, math, struct, sys

import numpy as np

E, H, C = 8, 32, 65
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-5, 64, 600000, 100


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
    assert d == 16
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # init
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    def init_w(fan_in, fan_out):
        return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / (fan_in + fan_out))).astype(np.float32)
    def init_b(size):
        return np.zeros(size, np.float32)

    W_xz, W_hz, b_z = init_w(E, H), init_w(H, H), init_b(H)
    W_xr, W_hr, b_r = init_w(E, H), init_w(H, H), init_b(H)
    W_xh, W_hh, b_h = init_w(E, H), init_w(H, H), init_b(H)
    W_out, b_out = init_w(H, C), init_b(C)

    params = [emb, W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xh, W_hh, b_h, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            h = np.zeros((bsz, H), np.float32)
            hs = [h.copy()]
            for step in range(d):
                x = emb[xb[:, step]]  # (bsz, E)
                z = sigmoid(x @ W_xz + h @ W_hz + b_z)
                r = sigmoid(x @ W_xr + h @ W_hr + b_r)
                h_tilde = np.tanh(x @ W_xh + (r * h) @ W_hh + b_h)
                h = (1 - z) * h + z * h_tilde
                hs.append(h.copy())

            # output
            logits = h @ W_out + b_out
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_out = probs / bsz

            # backward
            g_h = grad_out @ W_out.T
            g_W_out = hs[-1].T @ grad_out
            g_b_out = grad_out.sum(0)

            # GRU backward through time
            g_W_xz = g_W_hz = g_b_z = np.zeros_like(W_xz), np.zeros_like(W_hz), np.zeros_like(b_z)
            g_W_xr = g_W_hr = g_b_r = np.zeros_like(W_xr), np.zeros_like(W_hr), np.zeros_like(b_r)
            g_W_xh = g_W_hh = g_b_h = np.zeros_like(W_xh), np.zeros_like(W_hh), np.zeros_like(b_h)
            g_emb = np.zeros_like(emb)

            dh_next = g_h
            for step in reversed(range(d)):
                h_prev = hs[step]
                h_cur = hs[step + 1]
                x = emb[xb[:, step]]

                z = sigmoid(x @ W_xz + h_prev @ W_hz + b_z)
                r = sigmoid(x @ W_xr + h_prev @ W_hr + b_r)
                h_tilde = np.tanh(x @ W_xh + (r * h_prev) @ W_hh + b_h)

                dh = dh_next
                dz = dh * (h_tilde - h_prev)
                dh_tilde = dh * z
                dr = dh_tilde * (1 - h_tilde**2) * (h_prev @ W_hh)

                dz_sig = dz * z * (1 - z)
                dr_sig = dr * r * (1 - r)

                g_W_xz += x.T @ dz_sig
                g_W_hz += h_prev.T @ dz_sig
                g_b_z += dz_sig.sum(0)

                g_W_xr += x.T @ dr_sig
                g_W_hr += h_prev.T @ dr_sig
                g_b_r += dr_sig.sum(0)

                g_W_xh += x.T @ (dh_tilde * (1 - h_tilde**2))
                g_W_hh += (r * h_prev).T @ (dh_tilde * (1 - h_tilde**2))
                g_b_h += (dh_tilde * (1 - h_tilde**2)).sum(0)

                dx = (dz_sig @ W_xz.T + dr_sig @ W_xr.T + (dh_tilde * (1 - h_tilde**2)) @ W_xh.T)
                dh_prev = (dz_sig @ W_hz.T + dr_sig @ W_hr.T +
                           (dh_tilde * (1 - h_tilde**2)) @ W_hh.T * r +
                           dh * (1 - z))

                np.add.at(g_emb, xb[:, step], dx)
                dh_next = dh_prev

            grads = [g_emb, g_W_xz, g_W_hz, g_b_z, g_W_xr, g_W_hr, g_b_r,
                     g_W_xh, g_W_hh, g_b_h, g_W_out, g_b_out]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x47525531, d, H, E, C)
    out += emb.astype("<f4").tobytes()
    out += W_xz.astype("<f4").tobytes() + W_hz.astype("<f4").tobytes() + b_z.astype("<f4").tobytes()
    out += W_xr.astype("<f4").tobytes() + W_hr.astype("<f4").tobytes() + b_r.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes() + W_hh.astype("<f4").tobytes() + b_h.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes() + b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tinygru inference: ./infer weights.bin in.rec N
 * GRU with 8-dim embeddings, 32 hidden units, 65 classes. */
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
    int d = hd[1], H = hd[2], E = hd[3], C = hd[4];
    if (d != 16 || H != 32 || E != 8 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)256 * E + 3L * (E * H + H * H + H) + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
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
    float *x_emb = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));
            /* z = sigmoid(x W_xz + h W_hz + b_z) */
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_xz[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hz[k2 * H + j];
                z[j] = sigmoid(sum);
            }
            /* r = sigmoid(x W_xr + h W_hr + b_r) */
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_xr[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hr[k2 * H + j];
                r[j] = sigmoid(sum);
            }
            /* h_tilde = tanh(x W_xh + (r*h) W_hh + b_h) */
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_xh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h[k2] * W_hh[k2 * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            /* h = (1-z)*h + z*h_tilde */
            for (int j = 0; j < H; j++) h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            memcpy(h, h_new, H * sizeof(float));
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