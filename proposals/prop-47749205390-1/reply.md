```hypothesis
Family: label-gru (single-layer GRU with byte embeddings). A tiny GRU processes the 16-byte context sequentially, capturing local sequential dependencies that n-gram models miss while staying extremely small. With embedding size 8 and hidden size 32 (~8k parameters), it should surpass the 0.5157 Kneser-Ney baseline on dev. If dev accuracy ≤ 0.5157, the hypothesis fails.
```
```python
"""label-gru: single-layer GRU with byte embeddings for 16-byte context next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x47525531, d, E, H, C; then float32 arrays in order:
  emb[256][E], Wz[(E+H)][H], Wr[(E+H)][H], Wh[(E+H)][H], bz[H], br[H], bh[H], Wout[H][C], bout[C]."""
import json, math, struct, sys

import numpy as np

E = 8          # embedding dim
H = 32         # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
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

def gru_forward(x, h_prev, Wz, Wr, Wh, bz, br, bh):
    """x: (B, E), h_prev: (B, H) -> h_new: (B, H)"""
    xh = np.concatenate([x, h_prev], axis=1)           # (B, E+H)
    z = sigmoid(xh @ Wz + bz)
    r = sigmoid(xh @ Wr + br)
    xh_r = np.concatenate([x, r * h_prev], axis=1)
    h_tilde = np.tanh(xh_r @ Wh + bh)
    h_new = (1 - z) * h_prev + z * h_tilde
    return h_new, (xh, z, r, h_tilde)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    assert d == 16

    rng = np.random.default_rng(SEED)
    # init
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    def init_w(fan_in, fan_out):
        return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    Wz = init_w(E + H, H); Wr = init_w(E + H, H); Wh = init_w(E + H, H)
    bz = np.zeros(H, np.float32); br = np.zeros(H, np.float32); bh = np.zeros(H, np.float32)
    Wout = init_w(H, C); bout = np.zeros(C, np.float32)

    params = [emb, Wz, Wr, Wh, bz, br, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    total_steps = min(MAX_EPOCHS, math.ceil(600000 / n)) * steps_per_epoch

    for epoch in range(min(MAX_EPOCHS, math.ceil(600000 / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, 16)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # forward
            h = np.zeros((B, H), np.float32)
            cache = []
            for step in range(d):
                x_emb = emb[xb[:, step]]          # (B, E)
                h, c = gru_forward(x_emb, h, Wz, Wr, Wh, bz, br, bh)
                cache.append((x_emb, h, c))       # store for backward

            # output logits
            logits = h @ Wout + bout               # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            # backward
            grad_Wout = h.T @ grad_logits
            grad_bout = grad_logits.sum(0)
            grad_h = grad_logits @ Wout.T

            # GRU backward through time
            grad_Wz = np.zeros_like(Wz); grad_Wr = np.zeros_like(Wr); grad_Wh = np.zeros_like(Wh)
            grad_bz = np.zeros_like(bz); grad_br = np.zeros_like(br); grad_bh = np.zeros_like(bh)
            grad_emb = np.zeros_like(emb)

            next_grad_h = grad_h
            for step in reversed(range(d)):
                x_emb, h_new, (xh, z, r, h_tilde) = cache[step]
                h_prev = np.zeros((B, H), np.float32) if step == 0 else cache[step-1][1]

                # gradients for h_new
                grad_h_new = next_grad_h
                # h_new = (1-z)*h_prev + z*h_tilde
                grad_z = (h_tilde - h_prev) * grad_h_new
                grad_h_tilde = z * grad_h_new
                grad_h_prev = (1 - z) * grad_h_new

                # z = sigmoid(xh @ Wz + bz)
                grad_z_pre = grad_z * z * (1 - z)
                grad_Wz += xh.T @ grad_z_pre
                grad_bz += grad_z_pre.sum(0)
                grad_xh_z = grad_z_pre @ Wz.T

                # r = sigmoid(xh @ Wr + br)
                grad_r = (h_prev * grad_h_tilde * (1 - h_tilde * h_tilde)) @ Wh[:, H:].T  # wait, need to split
                # Actually, let's recompute carefully:
                # xh_r = [x, r * h_prev]
                # h_tilde = tanh(xh_r @ Wh + bh)
                # So grad for h_tilde pre = grad_h_tilde * (1 - h_tilde^2)
                grad_h_tilde_pre = grad_h_tilde * (1 - h_tilde * h_tilde)
                # Wh is (E+H, H). Split into Wh_x (E, H) and Wh_h (H, H)
                Wh_x = Wh[:E]; Wh_h = Wh[E:]
                grad_xh_r = grad_h_tilde_pre @ Wh.T   # (B, E+H)
                grad_Wh += np.concatenate([x_emb, r * h_prev], axis=1).T @ grad_h_tilde_pre
                grad_bh += grad_h_tilde_pre.sum(0)
                # split grad_xh_r
                grad_x_emb_r = grad_xh_r[:, :E]
                grad_rh = grad_xh_r[:, E:]
                # r * h_prev: grad_r = (grad_rh * h_prev).sum(1), grad_h_prev_r = grad_rh * r
                grad_r = (grad_rh * h_prev).sum(axis=1, keepdims=True)  # (B,1) -> will broadcast
                grad_h_prev += grad_rh * r

                # r = sigmoid(xh @ Wr + br)
                grad_r_pre = grad_r * r * (1 - r)
                grad_Wr += xh.T @ grad_r_pre
                grad_br += grad_r_pre.sum(0)
                grad_xh_r2 = grad_r_pre @ Wr.T

                # total grad_xh = grad_xh_z + grad_xh_r2
                grad_xh = grad_xh_z + grad_xh_r2
                grad_x_emb = grad_xh[:, :E]
                grad_h_prev += grad_xh[:, E:]

                # accumulate embedding grads
                for b in range(B):
                    grad_emb[xb[b, step]] += grad_x_emb[b] + grad_x_emb_r[b]

                next_grad_h = grad_h_prev

            # L2 regularization gradients
            for p, g in zip(params, [grad_emb, grad_Wz, grad_Wr, grad_Wh, grad_bz, grad_br, grad_bh, grad_Wout, grad_bout]):
                if p is not emb and p not in (bz, br, bh, bout):
                    g += L2 * p

            # clip
            all_grads = [grad_emb, grad_Wz, grad_Wr, grad_Wh, grad_bz, grad_br, grad_bh, grad_Wout, grad_bout]
            total_norm = math.sqrt(sum(np.sum(g * g) for g in all_grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                for g in all_grads:
                    g *= scale

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, all_grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x47525531, d, E, H, C)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index.
 * Weights format: magic 0x47525531, int32 d, E, H, C; then float32 arrays:
 *   emb[256][E], Wz[(E+H)][H], Wr[(E+H)][H], Wh[(E+H)][H],
 *   bz[H], br[H], bh[H], Wout[H][C], bout[C] */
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
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 8 || H != 32 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L
        + 4L * (256L * E + 3L * (E + H) * H + 3L * H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += (E + H) * H;
    const float *Wr = p; p += (E + H) * H;
    const float *Wh = p; p += (E + H) * H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *xh = malloc((E + H) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            memcpy(xh, e, E * sizeof(float));
            memcpy(xh + E, h, H * sizeof(float));

            float z[H], r[H], h_tilde[H];
            for (int u = 0; u < H; u++) {
                float sum_z = bz[u], sum_r = br[u];
                for (int v = 0; v < E + H; v++) {
                    sum_z += xh[v] * Wz[v * H + u];
                    sum_r += xh[v] * Wr[v * H + u];
                }
                z[u] = sigmoidf(sum_z);
                r[u] = sigmoidf(sum_r);
            }
            for (int u = 0; u < H; u++) {
                float sum_h = bh[u];
                for (int v = 0; v < E; v++) sum_h += e[v] * Wh[v * H + u];
                for (int v = 0; v < H; v++) sum_h += r[v] * h[v] * Wh[(E + v) * H + u];
                h_tilde[u] = tanhf(sum_h);
            }
            for (int u = 0; u < H; u++) {
                h[u] = (1.0f - z[u]) * h[u] + z[u] * h_tilde[u];
            }
        }
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int u = 0; u < H; u++) sum += h[u] * Wout[u * C + c];
            logits[c] = sum;
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```