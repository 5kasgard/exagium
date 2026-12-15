```hypothesis
Family: label-mixsuffix (Positional Mixture of Suffix Experts). 16 experts each use a suffix of the 16-byte context (lengths 1..16). A shared per-position/per-byte output embedding table (16×256×65) lets each expert compute logits by summing its suffix's embeddings. A separate gating table (16×256×16) produces context-dependent mixture weights via softmax. Final logits are the gated sum of expert logits. This captures variable-range dependencies better than fixed-order n-grams and learns to trust longer contexts only when reliable. Trained end-to-end with cross-entropy. Fails if gating collapses to a single expert or if 16 experts overfit the 24k training items.
```
```python
"""label-mixsuffix: Positional Mixture of Suffix Experts for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared output embeddings T[pos][byte][class] (16*256*C), expert k (k=1..16) sums last k positions.
Gating embeddings G[pos][byte][expert] (16*256*16), softmax over 16 experts gives mixture weights.
Final logits = sum_k weight_k * (bias_k + sum_{j=16-k}^{15} T[j][x_j]).
Exported as float32: magic 0x4D495853, d=16, E=16, C=65; T[d][256][C], G[d][256][E], bias_e[E], bias_c[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
E = 16  # number of experts = context length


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
    d, C = X.shape[1], card["classes"]
    assert d == 16 and C == 65
    rng = np.random.default_rng(SEED)

    # T: output embeddings [d, 256, C], G: gating embeddings [d, 256, E]
    T = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    G = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    bias_e = np.zeros(E, np.float32)
    bias_c = np.zeros(C, np.float32)

    params = [T, G, bias_e, bias_c]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Expert logits: for each expert k, sum T[16-k:16, xb[:, 16-k:16]] + bias_c + bias_e[k]
            # Shape: [bsz, E, C]
            expert_logits = np.zeros((bsz, E, C), np.float32)
            for k in range(1, E + 1):
                # positions d-k .. d-1
                pos_start = d - k
                # sum over positions
                ssum = np.zeros((bsz, C), np.float32)
                for j in range(pos_start, d):
                    ssum += T[j, xb[:, j]]
                expert_logits[:, k - 1] = ssum + bias_c + bias_e[k - 1]

            # Gating logits: sum G[j, xb[:, j]] + bias_e
            gating_logits = np.zeros((bsz, E), np.float32)
            for j in range(d):
                gating_logits += G[j, xb[:, j]]
            gating_logits += bias_e

            # Softmax over experts
            gating_logits -= gating_logits.max(axis=1, keepdims=True)
            gate_w = np.exp(gating_logits)
            gate_w /= gate_w.sum(axis=1, keepdims=True)  # [bsz, E]

            # Final logits: weighted sum of expert logits
            logits = np.sum(gate_w[:, :, None] * expert_logits, axis=1)  # [bsz, C]

            # Cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)  # [bsz, C]

            # Gradients
            # dL/d_expert_logits = gate_w[:, :, None] * grad_logits[:, None, :]  # [bsz, E, C]
            grad_expert = gate_w[:, :, None] * grad_logits[:, None, :]

            # dL/d_gate_w = sum_c expert_logits * grad_logits
            grad_gate_w = np.sum(expert_logits * grad_logits[:, None, :], axis=2)  # [bsz, E]

            # dL/d_gating_logits = gate_w * (grad_gate_w - sum_k gate_w * grad_gate_w)
            gate_sum = np.sum(gate_w * grad_gate_w, axis=1, keepdims=True)
            grad_gating_logits = gate_w * (grad_gate_w - gate_sum)

            # Accumulate parameter gradients
            grad_T = np.zeros_like(T)
            grad_G = np.zeros_like(G)
            grad_bias_e = np.zeros_like(bias_e)
            grad_bias_c = np.zeros_like(bias_c)

            # Gradient for T: each position j contributes to experts k where j >= d-k
            for j in range(d):
                for k in range(1, E + 1):
                    if j >= d - k:
                        # expert k uses position j
                        # grad_T[j, xb[:, j]] += grad_expert[:, k-1]
                        np.add.at(grad_T[j], xb[:, j], grad_expert[:, k - 1])

            # Gradient for G: all positions contribute to gating
            for j in range(d):
                np.add.at(grad_G[j], xb[:, j], grad_gating_logits)

            # Gradient for bias_e: from gating logits and expert logits
            grad_bias_e += grad_gating_logits.sum(axis=0)
            grad_bias_e += grad_expert.sum(axis=(0, 2))

            # Gradient for bias_c: from all expert logits (each expert adds bias_c)
            grad_bias_c += grad_expert.sum(axis=(0, 1))

            # L2 regularization
            grad_T += L2 * T
            grad_G += L2 * G
            grad_bias_e += L2 * bias_e
            grad_bias_c += L2 * bias_c

            grads = [grad_T, grad_G, grad_bias_e, grad_bias_c]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, C; then T[d][256][C], G[d][256][E], bias_e[E], bias_c[C]
    magic = 0x4D495853  # 'MIXS'
    out = struct.pack("<4i", magic, d, E, C)
    out += T.astype("<f4").tobytes()
    out += G.astype("<f4").tobytes()
    out += bias_e.astype("<f4").tobytes()
    out += bias_c.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-mixsuffix inference: ./infer weights.bin in.rec N
 * Weights: magic 0x4D495853, d=16, E=16, C=65; float32 T[d][256][C], G[d][256][E], bias_e[E], bias_c[C].
 * For each record: compute 16 expert logits (suffix sums of T), gating weights (softmax of G sums), combine, argmax. */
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
    if (nw < 16 || hd[0] != 0x4D495853) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 16 || E != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + 4L * ((long)d * 256 * C + (long)d * 256 * E + E + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *G = T + (long)d * 256 * C;
    const float *bias_e = G + (long)d * 256 * E;
    const float *bias_c = bias_e + E;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *expert_logits = malloc(sizeof(float) * E * C);
    float *gating_logits = malloc(sizeof(float) * E);
    float *gate_w = malloc(sizeof(float) * E);
    float *final_logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Expert logits: for each expert k (1..E), sum T[pos][xi[pos]] for pos = d-k .. d-1
        for (int e = 0; e < E; e++) {
            int klen = e + 1;
            float *el = expert_logits + (long)e * C;
            // start with bias_c + bias_e[e]
            for (int c = 0; c < C; c++) el[c] = bias_c[c] + bias_e[e];
            // add T contributions from last klen positions
            for (int j = d - klen; j < d; j++) {
                const float *trow = T + ((long)j * 256 + xi[j]) * C;
                for (int c = 0; c < C; c++) el[c] += trow[c];
            }
        }

        // Gating logits: sum G[pos][xi[pos]] + bias_e
        for (int e = 0; e < E; e++) gating_logits[e] = bias_e[e];
        for (int j = 0; j < d; j++) {
            const float *grow = G + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) gating_logits[e] += grow[e];
        }

        // Softmax over experts
        float maxg = gating_logits[0];
        for (int e = 1; e < E; e++) if (gating_logits[e] > maxg) maxg = gating_logits[e];
        float sum = 0.0f;
        for (int e = 0; e < E; e++) {
            gate_w[e] = expf(gating_logits[e] - maxg);
            sum += gate_w[e];
        }
        for (int e = 0; e < E; e++) gate_w[e] /= sum;

        // Final logits: weighted sum of expert logits
        for (int c = 0; c < C; c++) final_logits[c] = 0.0f;
        for (int e = 0; e < E; e++) {
            float w = gate_w[e];
            const float *el = expert_logits + (long)e * C;
            for (int c = 0; c < C; c++) final_logits[c] += w * el[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (final_logits[c] > final_logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(expert_logits); free(gating_logits); free(gate_w); free(final_logits);
    return 0;
}
```