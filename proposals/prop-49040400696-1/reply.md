```hypothesis
Family: label-gru — a single-layer GRU with byte embeddings processing the 16-byte context left-to-right.
Why: Character-level language modeling benefits from sequential state; a GRU can capture dependencies across the full 16 bytes (e.g., matching brackets, word endings, character names in Shakespeare) that a 5-gram Kneser-Ney misses, while staying tiny and fast.
Failure signal: dev accuracy ≤ 0.5157 (KN's score) or inference cost > 2× label-kn.
```

```python
"""GRU character-level LM for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: Embedding(256→32) → GRU(96) → Linear(96→65).
Exported as float32: magic 0x47525531, d=16, E=32, H=96, C=65,
emb[256*E], Wz[H*(E+H)] bz[H], Wr[H*(E+H)] br[H], Wh[H*(E+H)] bh[H], Wout[C*H] bout[C]."""
import json, math, struct, sys

import numpy as np

E, H, C = 32, 96, 65
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-5, 64, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def tanh(x): return np.tanh(x)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 16
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # params
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    fan = E + H
    scale = math.sqrt(6.0 / fan)
    Wz = (rng.uniform(-scale, scale, (H, fan))).astype(np.float32); bz = np.zeros(H, np.float32)
    Wr = (rng.uniform(-scale, scale, (H, fan))).astype(np.float32); br = np.zeros(H, np.float32)
    Wh = (rng.uniform(-scale, scale, (H, fan))).astype(np.float32); bh = np.zeros(H, np.float32)
    Wout = (rng.normal(0, 0.01, (C, H))).astype(np.float32); bout = np.zeros(C, np.float32)

    params = [emb, Wz, bz, Wr, br, Wh, bh, Wout, bout]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for ep in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            h = np.zeros((bsz, H), np.float32)
            xs = emb[xb]  # (bsz, d, E)
            for step in range(d):
                x = xs[:, step, :]  # (bsz, E)
                xh = np.concatenate([x, h], axis=1)  # (bsz, fan)
                z = sigmoid(xh @ Wz.T + bz)
                r = sigmoid(xh @ Wr.T + br)
                rh = r * h
                xrh = np.concatenate([x, rh], axis=1)
                hh = tanh(xrh @ Wh.T + bh)
                h = (1 - z) * h + z * hh

            logits = h @ Wout.T + bout  # (bsz, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grads_out = probs / bsz  # (bsz, C)

            # backward through output
            gWout = grads_out.T @ h + L2 * Wout
            gbout = grads_out.sum(axis=0)
            gh = grads_out @ Wout  # (bsz, H)

            # backward through GRU (BPTT)
            gWh = np.zeros_like(Wh); gbh = np.zeros_like(bh)
            gWz = np.zeros_like(Wz); gbz = np.zeros_like(bz)
            gWr = np.zeros_like(Wr); gbr = np.zeros_like(br)
            gemb = np.zeros_like(emb)

            # accumulators for h gradient at each step
            dh_next = np.zeros((bsz, H), np.float32)

            for step in reversed(range(d)):
                x = xs[:, step, :]
                h_prev = np.zeros((bsz, H), np.float32) if step == 0 else h_states[step-1]
                xh = np.concatenate([x, h_prev], axis=1)
                z = sigmoid(xh @ Wz.T + bz)
                r = sigmoid(xh @ Wr.T + br)
                rh = r * h_prev
                xrh = np.concatenate([x, rh], axis=1)
                hh = tanh(xrh @ Wh.T + bh)
                h_cur = (1 - z) * h_prev + z * hh

                # gradient wrt h_cur
                dh = gh + dh_next

                # dh/dz, dh/dhh, dh/dh_prev
                dz = dh * (hh - h_prev)
                dhh = dh * z
                dh_prev = dh * (1 - z)

                # gradients for hh
                dtanh = dhh * (1 - hh * hh)
                gWh += dtanh.T @ xrh
                gbh += dtanh.sum(axis=0)
                dxrh = dtanh @ Wh

                # split dxrh to dx2 and drh
                dx2 = dxrh[:, :E]
                drh = dxrh[:, E:]

                # gradients for rh = r * h_prev
                dr = drh * h_prev
                dh_prev += drh * r

                # gradients for r
                dsig_r = dr * r * (1 - r)
                gWr += dsig_r.T @ xh
                gbr += dsig_r.sum(axis=0)
                dxh_r = dsig_r @ Wr

                # gradients for z
                dsig_z = dz * z * (1 - z)
                gWz += dsig_z.T @ xh
                gbz += dsig_z.sum(axis=0)
                dxh_z = dsig_z @ Wz

                dxh = dxh_r + dxh_z
                dx1 = dxh[:, :E]
                dh_prev += dxh[:, E:]

                # accumulate embedding gradients
                for i in range(bsz):
                    gemb[xb[i, step]] += dx1[i] + dx2[i]

                dh_next = dh_prev
                gh = np.zeros((bsz, H), np.float32)  # only first step gets output grad
                # store h_states for next iteration
                if step == 0:
                    h_states = [h_cur]
                else:
                    h_states.insert(0, h_cur)

            # Adam update
            t += 1
            grads = [gemb, gWz, gbz, gWr, gbr, gWh, gbh, gWout, gbout]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x47525531  # "GRU1"
    out = struct.pack("<5i", magic, d, E, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* GRU character-level LM: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class 0..64). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 32 || H != 96 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20
        + 256L * E * 4
        + 3L * H * (E + H) * 4 + 3L * H * 4
        + (long)C * H * 4 + (long)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += H * (E + H); const float *bz = p; p += H;
    const float *Wr = p; p += H * (E + H); const float *br = p; p += H;
    const float *Wh = p; p += H * (E + H); const float *bh = p; p += H;
    const float *Wout = p; p += C * H; const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *xh = malloc((E + H) * sizeof(float));
    float *xrh = malloc((E + H) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            memcpy(xh, e, E * sizeof(float));
            memcpy(xh + E, h, H * sizeof(float));

            // z = sigmoid(Wz @ xh + bz)
            float z[H];
            for (int u = 0; u < H; u++) {
                float sum = bz[u];
                const float *w = Wz + u * (E + H);
                for (int v = 0; v < E + H; v++) sum += w[v] * xh[v];
                z[u] = sigmoidf(sum);
            }
            // r = sigmoid(Wr @ xh + br)
            float r[H];
            for (int u = 0; u < H; u++) {
                float sum = br[u];
                const float *w = Wr + u * (E + H);
                for (int v = 0; v < E + H; v++) sum += w[v] * xh[v];
                r[u] = sigmoidf(sum);
            }
            // rh = r * h
            for (int u = 0; u < H; u++) xrh[E + u] = r[u] * h[u];
            memcpy(xrh, e, E * sizeof(float));

            // hh = tanh(Wh @ xrh + bh)
            float hh[H];
            for (int u = 0; u < H; u++) {
                float sum = bh[u];
                const float *w = Wh + u * (E + H);
                for (int v = 0; v < E + H; v++) sum += w[v] * xrh[v];
                hh[u] = tanhf(sum);
            }
            // h = (1-z)*h + z*hh
            for (int u = 0; u < H; u++) h[u] = (1.0f - z[u]) * h[u] + z[u] * hh[u];
        }

        // logits = Wout @ h + bout
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            const float *w = Wout + c * H;
            for (int u = 0; u < H; u++) sum += w[u] * h[u];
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