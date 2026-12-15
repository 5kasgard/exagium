```hypothesis
Family: label-fm (Factorization Machine with per-class low-rank interactions).
Why: The Adult dataset has known feature interactions (e.g., education × occupation, capital-gain × hours). label-linear (0.8524) misses these; label-gbdt (0.8664) captures them but at 10× CPU cost. A Field-aware Factorization Machine adds pairwise interactions via tiny embeddings (K=4 per class) on top of the linear term, keeping inference at ~1k Ir/item while targeting >0.86 accuracy.
Failure signal: If dev accuracy ≤ 0.855 or Ir/item > 2000, the model is not a useful improvement over label-linear.
```

```python
"""label-fm: Linear + Factorization Machine (per-class, rank K=4) for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Exports: magic=0x464D4C31, d, K, C; T_lin[d,256,C], b_lin[C]; FM_emb[d,256,K*C], w_fm[C,K], b_fm[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x, dtype=np.float32)
    return e / e.sum(axis=1, keepdims=True)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]

    # Build linear encodings (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X_bytes[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X_bytes[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X_bytes[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    k = Z.shape[1]

    rng = np.random.default_rng(SEED)

    # Parameters
    W_lin = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    FM_emb = (rng.uniform(-0.01, 0.01, (d, 256, K * C))).astype(np.float32)  # small init
    w_fm = np.zeros((C, K), np.float32)
    b_fm = np.zeros(C, np.float32)

    params = [W_lin, b_lin, FM_emb, w_fm, b_fm]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, xb, yy = Z[idx], X_bytes[idx], y[idx]
            B = len(idx)

            # Linear logits
            logits_lin = z @ W_lin + b_lin  # (B, C)

            # FM forward
            sum_fm = np.zeros((B, C, K), np.float32)
            sum_sq_fm = np.zeros((B, C, K), np.float32)
            for j in range(d):
                vals = xb[:, j]
                emb = FM_emb[j, vals].reshape(B, C, K)
                sum_fm += emb
                sum_sq_fm += emb * emb
            interaction = 0.5 * (sum_fm * sum_fm - sum_sq_fm)  # (B, C, K)
            fm_score = np.sum(interaction * w_fm[None, :, :], axis=2) + b_fm  # (B, C)

            logits = logits_lin + fm_score
            probs = softmax(logits)
            probs[np.arange(B), yy] -= 1.0
            dlogits = (probs / B).astype(np.float32)  # (B, C)

            # Gradients
            dW_lin = z.T @ dlogits + L2 * W_lin
            db_lin = dlogits.sum(0) + L2 * b_lin

            dfm_score = dlogits
            db_fm = dfm_score.sum(0) + L2 * b_fm

            dinteraction = dfm_score[:, :, None] * w_fm[None, :, :]  # (B, C, K)
            dsum_fm = dinteraction * sum_fm
            dsum_sq_fm = -dinteraction

            dFM_emb = np.zeros_like(FM_emb)
            for j in range(d):
                vals = xb[:, j]
                emb = FM_emb[j, vals].reshape(B, C, K)
                demb = dsum_fm + 2.0 * emb * dsum_sq_fm  # (B, C, K)
                np.add.at(dFM_emb[j], vals, demb.reshape(B, K * C))
            dFM_emb += L2 * FM_emb

            dw_fm = np.sum(interaction * dfm_score[:, :, None], axis=0) + L2 * w_fm

            grads = [dW_lin, db_lin, dFM_emb, dw_fm, db_fm]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Fold linear weights into per-feature lookup tables T_lin[d,256,C]
    T_lin = np.zeros((d, 256, C), np.float32)
    off = 0
    for j, E in enumerate(enc):
        T_lin[j] = (E.astype(np.float32) @ W_lin[off:off + E.shape[1]]).astype(np.float32)
        off += E.shape[1]

    # Export
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, K, C)
    out += T_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += FM_emb.astype("<f4").tobytes()
    out += w_fm.astype("<f4").tobytes()
    out += b_fm.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *T_lin = p; p += (long)d * 256 * C;
    const float *b_lin = p; p += C;
    const float *FM_emb = p; p += (long)d * 256 * K * C;
    const float *w_fm = p; p += (long)C * K;
    const float *b_fm = p; p += C;

    long expected = 16 + 4L * ((long)d * 256 * C + C + (long)d * 256 * K * C + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score[2];  // C=2 fixed for this task, but keep generic
        for (int c = 0; c < C; c++) score[c] = b_lin[c] + b_fm[c];

        float sum_fm[2][4];  // C=2, K=4 max
        float sum_sq_fm[2][4];
        for (int c = 0; c < C; c++)
            for (int u = 0; u < K; u++)
                sum_fm[c][u] = sum_sq_fm[c][u] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *tlin = T_lin + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) score[c] += tlin[c];

            const float *emb = FM_emb + ((long)j * 256 + v) * K * C;
            for (int c = 0; c < C; c++) {
                const float *ec = emb + (long)c * K;
                for (int u = 0; u < K; u++) {
                    float val = ec[u];
                    sum_fm[c][u] += val;
                    sum_sq_fm[c][u] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int u = 0; u < K; u++) {
                float s = sum_fm[c][u];
                float sq = sum_sq_fm[c][u];
                inter += 0.5f * (s * s - sq) * w_fm[(long)c * K + u];
            }
            score[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```