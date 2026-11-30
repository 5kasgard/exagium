```hypothesis
Factorization Machine (FM) with k=4 latent dimensions captures pairwise feature interactions crucial for Adult's categorical features (e.g., education×occupation) while maintaining O(k·nnz) inference via the FM trick. The encoding mirrors label-linear (z-scored ordinal, one-hot categorical) for fair comparison. Deterministic Adam training on the full training set. If dev accuracy ≤ 0.8524 or Ir/item ≥ 719, the model fails to improve on label-linear.
```

```python
"""Factorization Machine (degree-2) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal z-scored, categorical one-hot over training values (same as label-linear).
FM: w0 + w·x + Σ_f 0.5[(Σ_i v_if x_i)² - Σ_i (v_if x_i)²]. Adam lr=3e-3, L2=1e-4, batch=64, epochs≤100.
Exports: magic 0x464D3231, d, D, k, C; float32 w0[C], w[C*D], V[C*D*k]."""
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


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build encoding matrices (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    # Encode full dataset to Z (n x D)
    Z_list = [E[X[:, j]] for j, E in enumerate(enc)]
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)
    n, D = Z.shape

    # Precompute non-zero indices per sample for sparse FM updates
    # Each original feature contributes exactly one non-zero in Z (ordinal:1, cat:one-hot)
    # So nnz per sample = 14
    nz_indices = []
    nz_values = []
    for i in range(n):
        idx = np.where(Z[i] != 0)[0]
        nz_indices.append(idx.astype(np.int32))
        nz_values.append(Z[i, idx].astype(np.float32))

    # Initialize parameters
    w0 = np.zeros(C, np.float32)
    w = (rng.uniform(-0.01, 0.01, (C, D)) * math.sqrt(6.0 / D)).astype(np.float32)
    V = (rng.uniform(-0.01, 0.01, (C, D, K)) * math.sqrt(6.0 / D)).astype(np.float32)

    params = [w0, w, V]
    state_m = [np.zeros_like(p) for p in params]
    state_v = [np.zeros_like(p) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            yy = y[idx]
            bsz = len(yy)

            # Forward pass
            scores = np.zeros((bsz, C), np.float32)
            for c in range(C):
                scores[:, c] = w0[c]
                # Linear term
                for ii, i in enumerate(idx):
                    nz_i = nz_indices[i]
                    nz_v = nz_values[i]
                    scores[ii, c] += np.dot(w[c, nz_i], nz_v)
                # FM interaction term
                for f in range(K):
                    sum_f = np.zeros(bsz, np.float32)
                    sum_sq_f = np.zeros(bsz, np.float32)
                    for ii, i in enumerate(idx):
                        nz_i = nz_indices[i]
                        nz_v = nz_values[i]
                        Vf = V[c, nz_i, f]  # (nnz,)
                        d = Vf * nz_v
                        sum_f[ii] = d.sum()
                        sum_sq_f[ii] = (d * d).sum()
                    scores[:, c] += 0.5 * (sum_f * sum_f - sum_sq_f)

            # Softmax gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_scores = probs / bsz  # (bsz, C)

            # Gradients
            gw0 = np.zeros(C, np.float32)
            gw = np.zeros((C, D), np.float32)
            gV = np.zeros((C, D, K), np.float32)

            for c in range(C):
                g_sc = grad_scores[:, c]  # (bsz,)
                gw0[c] = g_sc.sum()
                # Linear gradient
                for ii, i in enumerate(idx):
                    nz_i = nz_indices[i]
                    nz_v = nz_values[i]
                    gw[c, nz_i] += g_sc[ii] * nz_v
                # FM gradient
                for f in range(K):
                    # Precompute sum_f for each sample
                    sum_f = np.zeros(bsz, np.float32)
                    for ii, i in enumerate(idx):
                        nz_i = nz_indices[i]
                        nz_v = nz_values[i]
                        Vf = V[c, nz_i, f]
                        sum_f[ii] = (Vf * nz_v).sum()
                    # Gradient for V: g_sc * (sum_f * x_i - v_if * x_i^2)
                    for ii, i in enumerate(idx):
                        nz_i = nz_indices[i]
                        nz_v = nz_values[i]
                        factor = g_sc[ii] * (sum_f[ii] - V[c, nz_i, f] * nz_v)
                        gV[c, nz_i, f] += factor * nz_v

            # Adam update
            grads = [gw0, gw, gV]
            t += 1
            for p, gr, m, v in zip(params, grads, state_m, state_v):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<5i", 0x464D3231, X.shape[1], D, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree-2) for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Encoding: ordinal z-scored, categorical one-hot (same as train).
 * FM score per class: w0 + w·x + Σ_f 0.5[(Σ_i v_if x_i)² - Σ_i (v_if x_i)²].
 * Output: one byte class index (argmax). Format: 4-byte LE length + bytes. */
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

/* Hardcoded encoding parameters from training (must match train.py).
 * For Adult: 6 ordinal, 8 categorical. We reconstruct the same encoding at inference.
 * Since we cannot store the full encoding tables in weights (too large), we rely on the fact
 * that the input is already pre-quantized: ordinal are z-scored bins (0-255), categorical are indices.
 * The train.py computes per-column stats on training data. We must store those stats in weights.
 * However, the label-linear approach stores per-byte lookup tables T[d][256][W].
 * For FM, we need the encoded vector Z (dimension D). We can store the same per-byte lookup for linear term,
 * and for V we need per-encoded-feature vectors. Since D is sum of cardinalities, we can store V as
 * a flattened array indexed by encoded feature index.
 * But we also need to map input byte -> encoded feature indices (for categorical) or scaled value (for ordinal).
 * Simplest: store the same T[d][256][W] for linear term w, and for V we store V_flat[encoded_dim][K].
 * We also need to know the mapping from input column to encoded feature indices.
 * Let's follow label-linear exactly: they store T[d][256][W] where W=H or C.
 * For FM, we have w0[C], w[C*D], V[C*D*K]. We can store per-byte contributions to w and V.
 * For ordinal column j: input byte x -> contributes to one encoded feature (index off) with value (x-mu)/sd.
 * So w contribution: w[c][off] * (x-mu)/sd. V contribution: V[c][off][f] * (x-mu)/sd.
 * For categorical column j: input byte x -> if x in seen_vals, contributes to encoded feature off + idx with value 1.
 * So w contribution: w[c][off+idx]. V contribution: V[c][off+idx][f].
 * We can precompute for each column j and byte value x (0-255):
 *   - linear weight contribution per class: sum over encoded features (w[c][enc_idx] * enc_val)
 *   - V contribution per class per factor: sum over encoded features (V[c][enc_idx][f] * enc_val)
 * But wait, the FM interaction term requires sum_f (sum_i v_if x_i)^2 - sum_i (v_if x_i)^2.
 * This is NOT linear in x. We cannot precompute the interaction term per byte independently.
 * We MUST compute the encoded vector Z (sparse) and then compute FM.
 * So we need to reconstruct Z for each input record. Since D is small (~100) and nnz=14, we can do this at inference.
 * We need to store the encoding parameters: for each column j:
 *   - type (ordinal/categorical)
 *   - if ordinal: mu, sd, encoded index (off)
 *   - if categorical: list of seen values (to map byte -> encoded index or -1 for unseen)
 * This is exactly what label-linear does implicitly via T[j][256][W]. We can store similar lookup tables.
 * Let's store in weights:
 *   magic, d, D, K, C
 *   w0[C]
 *   For each class c:
 *     For each encoded feature i (0..D-1): w[c][i]
 *     For each encoded feature i, factor f: V[c][i][f]
 *   Then for each input column j (0..d-1), for each byte value x (0..255):
 *     - the encoded feature index (or -1 if unseen categorical) and the encoded value (float)
 * Since d=14, 256 values each, we can store two arrays:
 *   enc_idx[d][256] : int16 (encoded feature index, -1 for unseen)
 *   enc_val[d][256] : float32 (encoded value, 0 for unseen)
 * This is 14*256*(2+4) = 21504 bytes. Acceptable.
 * Then at inference, for each record, we build Z sparse (14 nonzeros) by looking up each byte.
 * Then compute FM scores.
 */

typedef struct {
    int16_t idx;   // encoded feature index, -1 if unseen
    float val;     // encoded value
} EncEntry;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || D < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 20
        + 4L * C                          // w0
        + 4L * C * D                      // w
        + 4L * C * D * K                  // V
        + 2L * d * 256                    // enc_idx (int16)
        + 4L * d * 256;                   // enc_val (float32)
    if (nw != (long)expected) {
        fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected);
        return 3;
    }

    const float *w0 = (const float *)(hd + 5);
    const float *w = w0 + C;
    const float *V = w + (long)C * D;
    const int16_t *enc_idx = (const int16_t *)(V + (long)C * D * K);
    const float *enc_val = (const float *)(enc_idx + (long)d * 256);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary arrays for sparse encoded vector (max nnz = d)
    int nz_idx[16]; // d <= 14
    float nz_val[16];
    float scores[16]; // C <= 16 (2 for adult)
    float sum_f[16], sum_sq_f[16]; // per class per factor

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build sparse encoded vector
        int nnz = 0;
        for (int j = 0; j < d; j++) {
            int idx = enc_idx[(long)j * 256 + xi[j]];
            float val = enc_val[(long)j * 256 + xi[j]];
            if (idx >= 0 && val != 0.0f) {
                nz_idx[nnz] = idx;
                nz_val[nnz] = val;
                nnz++;
            }
        }

        // Compute scores per class
        for (int c = 0; c < C; c++) {
            scores[c] = w0[c];
            // Linear term
            for (int nz = 0; nz < nnz; nz++) {
                scores[c] += w[(long)c * D + nz_idx[nz]] * nz_val[nz];
            }
            // FM interaction term
            for (int f = 0; f < K; f++) {
                sum_f[c] = 0.0f;
                sum_sq_f[c] = 0.0f;
                for (int nz = 0; nz < nnz; nz++) {
                    float v = V[((long)c * D + nz_idx[nz]) * K + f];
                    float dval = v * nz_val[nz];
                    sum_f[c] += dval;
                    sum_sq_f[c] += dval * dval;
                }
                scores[c] += 0.5f * (sum_f[c] * sum_f[c] - sum_sq_f[c]);
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```