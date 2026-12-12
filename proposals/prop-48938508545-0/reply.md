```hypothesis
Family: label-moe2 (mixture of 2 linear experts with a linear gate).
Why: Optdigits pixels have local correlations; a single linear model cannot capture piecewise linear boundaries. A mixture of two linear experts with a learned gate adds minimal parameters (~2.2x linear) and inference cost (~2x linear) but can model non-linear decision boundaries. The per-pixel lookup table structure from label-linear is reused for all three linear components (expert1, expert2, gate), keeping inference fast and memory-local.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 12000 (more than ~2.4x linear cost).
```

```python
"""Mixture of 2 linear experts with a linear gate for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Exports per-byte lookup tables for two experts and a 2-class gate.
Format: magic 0x4D4F4532, d, C; float32 T1[d][256][C], T2[d][256][C], Tg[d][256][2];
        b1[C], b2[C], bg[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_logits(S):
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    return P


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    rng = np.random.default_rng(SEED)

    # Per-pixel encoders (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    # Build design matrix Z: concatenated per-pixel encodings
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape

    # Parameters: W1[k,C], b1[C], W2[k,C], b2[C], Wg[k,2], bg[2]
    scale = math.sqrt(6.0 / k)
    W1 = (rng.uniform(-1, 1, (k, C)) * scale).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    W2 = (rng.uniform(-1, 1, (k, C)) * scale).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    Wg = (rng.uniform(-1, 1, (k, 2)) * scale).astype(np.float32)
    bg = np.zeros(2, np.float32)

    params = [W1, b1, W2, b2, Wg, bg]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            m = len(yy)

            # Forward
            logits1 = z @ W1 + b1          # (m, C)
            logits2 = z @ W2 + b2          # (m, C)
            gate_logits = z @ Wg + bg      # (m, 2)

            P1 = softmax_logits(logits1)
            P2 = softmax_logits(logits2)
            Pg = softmax_logits(gate_logits)

            # Mixture prediction
            Pmix = Pg[:, 0:1] * P1 + Pg[:, 1:2] * P2  # (m, C)

            # Gradients on logits (cross-entropy)
            dL_dlogits_mix = Pmix.copy()
            dL_dlogits_mix[np.arange(m), yy] -= 1.0
            dL_dlogits_mix /= m

            # Backprop through mixture
            dL_dP1 = dL_dlogits_mix * Pg[:, 0:1]
            dL_dP2 = dL_dlogits_mix * Pg[:, 1:2]

            # dL/dlogits for experts
            dL_dlogits1 = P1 * (dL_dP1 - (dL_dP1 * P1).sum(axis=1, keepdims=True))
            dL_dlogits2 = P2 * (dL_dP2 - (dL_dP2 * P2).sum(axis=1, keepdims=True))

            # dL/dgate_logits
            dL_dgate = np.zeros((m, 2), np.float32)
            dL_dgate[:, 0] = (dL_dlogits_mix * P1).sum(axis=1)
            dL_dgate[:, 1] = (dL_dlogits_mix * P2).sum(axis=1)
            dL_dgate = Pg * (dL_dgate - (dL_dgate * Pg).sum(axis=1, keepdims=True))

            # Parameter gradients
            grads = [
                z.T @ dL_dlogits1 + L2 * W1,
                dL_dlogits1.sum(0),
                z.T @ dL_dlogits2 + L2 * W2,
                dL_dlogits2.sum(0),
                z.T @ dL_dgate + L2 * Wg,
                dL_dgate.sum(0),
            ]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m1, v1 = state[i]
                m1 *= 0.9; m1 += 0.1 * gr
                v1 *= 0.999; v1 += 0.001 * gr * gr
                m_hat = m1 / (1 - 0.9 ** t)
                v_hat = v1 / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export per-byte lookup tables for each linear component
    # T1: [d, 256, C], T2: [d, 256, C], Tg: [d, 256, 2]
    T1_list, T2_list, Tg_list = [], [], []
    off = 0
    for E in enc:
        w = E.shape[1]
        T1_list.append((E.astype(np.float32) @ W1[off:off + w]).astype(np.float32))
        T2_list.append((E.astype(np.float32) @ W2[off:off + w]).astype(np.float32))
        Tg_list.append((E.astype(np.float32) @ Wg[off:off + w]).astype(np.float32))
        off += w

    T1_arr = np.stack(T1_list)  # [d, 256, C]
    T2_arr = np.stack(T2_list)
    Tg_arr = np.stack(Tg_list)  # [d, 256, 2]

    magic = 0x4D4F4532  # "MOE2"
    hdr = struct.pack("<3i", magic, d, C)
    out = hdr
    out += T1_arr.astype("<f4").tobytes()
    out += T2_arr.astype("<f4").tobytes()
    out += Tg_arr.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += bg.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Mixture of 2 linear experts with linear gate: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (argmax).
 * Weights format: magic 0x4D4F4532, int32 d, C;
 *   float32 T1[d][256][C], T2[d][256][C], Tg[d][256][2];
 *   float32 b1[C], b2[C], bg[2]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x4D4F4532) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }

    // Sizes
    long sz_T1 = (long)d * 256 * C;
    long sz_T2 = sz_T1;
    long sz_Tg = (long)d * 256 * 2;
    long sz_b1 = C;
    long sz_b2 = C;
    long sz_bg = 2;
    long expected = 12 + 4L * (sz_T1 + sz_T2 + sz_Tg + sz_b1 + sz_b2 + sz_bg);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T1 = (const float *)(hd + 3);
    const float *T2 = T1 + sz_T1;
    const float *Tg = T2 + sz_T2;
    const float *b1 = Tg + sz_Tg;
    const float *b2 = b1 + sz_b1;
    const float *bg = b2 + sz_b2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * C);
    float *acc2 = malloc(sizeof(float) * C);
    float *accg = malloc(sizeof(float) * 2);
    float *s1 = malloc(sizeof(float) * C);
    float *s2 = malloc(sizeof(float) * C);
    float *sg = malloc(sizeof(float) * 2);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize with biases
        for (int c = 0; c < C; c++) { acc1[c] = b1[c]; acc2[c] = b2[c]; }
        accg[0] = bg[0]; accg[1] = bg[1];

        // Accumulate per-pixel contributions
        for (int j = 0; j < d; j++) {
            const float *t1 = T1 + ((long)j * 256 + xi[j]) * C;
            const float *t2 = T2 + ((long)j * 256 + xi[j]) * C;
            const float *tg = Tg + ((long)j * 256 + xi[j]) * 2;
            for (int c = 0; c < C; c++) { acc1[c] += t1[c]; acc2[c] += t2[c]; }
            accg[0] += tg[0]; accg[1] += tg[1];
        }

        // Softmax gate
        float gmax = accg[0] > accg[1] ? accg[0] : accg[1];
        float eg0 = expf(accg[0] - gmax);
        float eg1 = expf(accg[1] - gmax);
        float gsum = eg0 + eg1;
        float pg0 = eg0 / gsum;
        float pg1 = eg1 / gsum;

        // Softmax experts
        float max1 = acc1[0], max2 = acc2[0];
        for (int c = 1; c < C; c++) { if (acc1[c] > max1) max1 = acc1[c]; if (acc2[c] > max2) max2 = acc2[c]; }
        float sum1 = 0, sum2 = 0;
        for (int c = 0; c < C; c++) { s1[c] = expf(acc1[c] - max1); sum1 += s1[c]; s2[c] = expf(acc2[c] - max2); sum2 += s2[c]; }
        for (int c = 0; c < C; c++) { s1[c] /= sum1; s2[c] /= sum2; }

        // Mixture
        unsigned char best = 0;
        float best_val = pg0 * s1[0] + pg1 * s2[0];
        for (int c = 1; c < C; c++) {
            float val = pg0 * s1[c] + pg1 * s2[c];
            if (val > best_val) { best_val = val; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```