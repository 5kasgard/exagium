```hypothesis
Family: label-gru16 — a small GRU (gated recurrent unit) with shared byte embeddings and positional encodings, processing the 16-byte context sequentially. Character-level language modeling benefits from recurrent state; a GRU with 64 hidden units and 32-dim embeddings (~30k params) fits the CPU budget and should capture longer dependencies than fixed-window n-grams or shallow MLPs. If dev accuracy does not exceed 0.52 (beating the 0.5157 Kneser-Ney baseline) the hypothesis fails.
```

```python
"""label-gru16: GRU next-char predictor.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x47525531, d=16, E=32, H=64, C=65
  float32 emb[256*E], pos_emb[d*E]
  float32 Wz[(E+H)*H], Wr[(E+H)*H], Wh[(E+H)*H]
  float32 bz[H], br[H], bh[H]
  float32 Wout[H*C], bout[C]"""
import json, math, struct, sys

import numpy as np

E, H = 32, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # params
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    pos_emb = (rng.uniform(-1, 1, (d, E)) * math.sqrt(6.0 / d)).astype(np.float32)
    # GRU: concat [h, x] -> (E+H)
    Wz = (rng.uniform(-1, 1, (E + H, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    Wr = (rng.uniform(-1, 1, (E + H, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    Wh = (rng.uniform(-1, 1, (E + H, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)
    Wout = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, pos_emb, Wz, Wr, Wh, bz, br, bh, Wout, bout]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = xb.shape[0]

            # forward
            h = np.zeros((bsz, H), np.float32)
            xs = emb[xb] + pos_emb[None, :, :]  # (bsz, d, E)
            # store for backward
            zs, rs, hs_tilde, hs = [], [], [], [h.copy()]
            for step in range(d):
                x = xs[:, step, :]
                cat = np.concatenate([h, x], axis=1)  # (bsz, E+H)
                z = sigmoid(cat @ Wz + bz)
                r = sigmoid(cat @ Wr + br)
                cat_r = np.concatenate([r * h, x], axis=1)
                h_tilde = np.tanh(cat_r @ Wh + bh)
                h = (1 - z) * h + z * h_tilde
                zs.append(z); rs.append(r); hs_tilde.append(h_tilde); hs.append(h.copy())

            # output
            logits = h @ Wout + bout
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_out = probs / bsz

            # backward
            grad_Wout = hs[-1].T @ grad_out + L2 * Wout
            grad_bout = grad_out.sum(axis=0)
            grad_h = grad_out @ Wout.T

            grad_Wz = np.zeros_like(Wz)
            grad_Wr = np.zeros_like(Wr)
            grad_Wh = np.zeros_like(Wh)
            grad_bz = np.zeros_like(bz)
            grad_br = np.zeros_like(br)
            grad_bh = np.zeros_like(bh)
            grad_emb = np.zeros_like(emb)
            grad_pos_emb = np.zeros_like(pos_emb)

            for step in reversed(range(d)):
                z, r, h_tilde, h_prev = zs[step], rs[step], hs_tilde[step], hs[step]
                x = xs[:, step, :]
                cat = np.concatenate([h_prev, x], axis=1)
                cat_r = np.concatenate([r * h_prev, x], axis=1)

                # gradients for h
                dh = grad_h
                # h = (1-z)*h_prev + z*h_tilde
                grad_z = dh * (h_tilde - h_prev)
                grad_h_tilde = dh * z
                grad_h_prev = dh * (1 - z)

                # z = sigmoid(cat @ Wz + bz)
                grad_z_pre = grad_z * z * (1 - z)
                grad_Wz += cat.T @ grad_z_pre
                grad_bz += grad_z_pre.sum(axis=0)
                grad_cat_z = grad_z_pre @ Wz.T

                # r = sigmoid(cat @ Wr + br)
                grad_h_tilde_pre = grad_h_tilde * (1 - h_tilde * h_tilde)  # tanh'
                grad_r = (grad_h_tilde_pre @ Wh[:, :H].T) * h_prev
                grad_r_pre = grad_r * r * (1 - r)
                grad_Wr += cat.T @ grad_r_pre
                grad_br += grad_r_pre.sum(axis=0)
                grad_cat_r = grad_r_pre @ Wr.T

                # h_tilde = tanh(cat_r @ Wh + bh)
                grad_Wh += cat_r.T @ grad_h_tilde_pre
                grad_bh += grad_h_tilde_pre.sum(axis=0)
                grad_cat_r_h = grad_h_tilde_pre @ Wh[:, :H].T
                grad_cat_r_x = grad_h_tilde_pre @ Wh[:, H:].T

                # accumulate grad for h_prev from cat and cat_r
                grad_h_prev += grad_cat_z[:, :H] + grad_cat_r[:, :H] + grad_cat_r_h
                grad_x = grad_cat_z[:, H:] + grad_cat_r[:, H:] + grad_cat_r_x

                # embedding gradients
                for i in range(bsz):
                    grad_emb[xb[i, step]] += grad_x[i]
                    grad_pos_emb[step] += grad_x[i]

                grad_h = grad_h_prev

            # Adam update
            grads = [grad_emb, grad_pos_emb, grad_Wz, grad_Wr, grad_Wh,
                     grad_bz, grad_br, grad_bh, grad_Wout, grad_bout]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<5i", 0x47525531, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes()
    out += bz.astype("<f4").tobytes()
    out += br.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += Wout.astype("<f4").tobytes()
    out += bout.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-gru16 inference: ./infer weights.bin in.rec N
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
    if (d != 16 || E != 32 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20
        + 4L * (256L * E + d * E)
        + 4L * (3L * (E + H) * H + 3L * H)
        + 4L * (H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *pos_emb = p; p += d * E;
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
    float *cat = malloc((E + H) * sizeof(float));
    float *cat_r = malloc((E + H) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            const float *pe = pos_emb + step * E;
            // cat = [h, x] where x = e + pe
            for (int j = 0; j < H; j++) cat[j] = h[j];
            for (int j = 0; j < E; j++) cat[H + j] = e[j] + pe[j];

            // z = sigmoid(cat @ Wz + bz)
            float z[H];
            for (int u = 0; u < H; u++) {
                float sum = bz[u];
                for (int v = 0; v < E + H; v++) sum += cat[v] * Wz[v * H + u];
                z[u] = sigmoid(sum);
            }
            // r = sigmoid(cat @ Wr + br)
            float r[H];
            for (int u = 0; u < H; u++) {
                float sum = br[u];
                for (int v = 0; v < E + H; v++) sum += cat[v] * Wr[v * H + u];
                r[u] = sigmoid(sum);
            }
            // cat_r = [r * h, x]
            for (int j = 0; j < H; j++) cat_r[j] = r[j] * h[j];
            for (int j = 0; j < E; j++) cat_r[H + j] = cat[H + j];

            // h_tilde = tanh(cat_r @ Wh + bh)
            float h_tilde[H];
            for (int u = 0; u < H; u++) {
                float sum = bh[u];
                for (int v = 0; v < E + H; v++) sum += cat_r[v] * Wh[v * H + u];
                h_tilde[u] = tanh_f(sum);
            }
            // h = (1 - z) * h + z * h_tilde
            for (int u = 0; u < H; u++) h[u] = (1.0f - z[u]) * h[u] + z[u] * h_tilde[u];
        }
        // logits = h @ Wout + bout
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int u = 0; u < H; u++) sum += h[u] * Wout[u * C + c];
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