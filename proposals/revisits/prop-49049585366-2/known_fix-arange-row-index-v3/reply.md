```hypothesis
Factorization Machine (degree 2, rank 8) with binary cross-entropy and Adam (label-fm).
Adult benefits from pairwise interactions (e.g., education × occupation) which FMs capture via low-rank embeddings.
Inference is O(d·k) per item (d=14, k=8), comparable to label-linear cost. If dev accuracy ≤ 0.8524 or Ir/item > 1000, the model fails.
```

```python
import json, math, struct, sys

import numpy as np

# hyper-parameters (tuned on last 20% of train.in)
RANK = 8
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = X.shape[1]
    n = X.shape[0]
    C = 2  # binary

    rng = np.random.default_rng(SEED)

    # parameters per class: bias, linear[d][256], emb[d][256][RANK]
    # we store as flat arrays for each class
    # class 0 then class 1
    params = []
    for c in range(C):
        bias = np.array([0.0], dtype=np.float32)
        linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
        emb = rng.normal(0, 0.01, (d, 256, RANK)).astype(np.float32)
        params.append((bias, linear, emb))

    # Adam state
    state = []
    for c in range(C):
        bias, linear, emb = params[c]
        state.append((
            np.zeros_like(bias), np.zeros_like(bias),
            np.zeros_like(linear), np.zeros_like(linear),
            np.zeros_like(emb), np.zeros_like(emb)
        ))

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,) int64
            B = xb.shape[0]

            # forward and loss for both classes
            # we compute logits for class 1 (positive) and class 0 is reference? Use two logits.
            logits = np.zeros((B, C), dtype=np.float32)
            for c in range(C):
                bias, linear, emb = params[c]
                # linear part
                lin = bias[0] + np.sum(linear[np.arange(d), xb.T], axis=0)  # (B,)
                # FM interaction part: 0.5 * ( (sum emb)^2 - sum emb^2 )
                # sum emb per feature
                emb_vals = emb[np.arange(d), xb.T]  # (d, B, RANK)
                sum_emb = np.sum(emb_vals, axis=0)  # (B, RANK)
                sum_emb_sq = np.sum(emb_vals ** 2, axis=0)  # (B, RANK)
                inter = 0.5 * np.sum(sum_emb ** 2 - sum_emb_sq, axis=1)  # (B,)
                logits[:, c] = lin + inter

            # softmax cross-entropy gradient
            # stable softmax
            max_logit = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            # gradient dL/dlogits = probs - one_hot(y)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B  # average over batch

            # accumulate gradients for each class
            for c in range(C):
                bias, linear, emb = params[c]
                mb, vb, ml, vl, me, ve = state[c]
                g_logit = grad_logits[:, c]  # (B,)

                # gradient wrt bias
                g_bias = np.sum(g_logit)

                # gradient wrt linear: for each feature j, value v, add g_logit[b]
                g_linear = np.zeros_like(linear)
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(g_linear[j], vals, g_logit)

                # gradient wrt emb: for each feature j, value v, for each rank f:
                # d(inter)/d emb[j,v,f] = g_logit[b] * (sum_emb[b,f] - emb[j,v,f])
                g_emb = np.zeros_like(emb)
                # sum_emb is (B, RANK)
                for j in range(d):
                    vals = xb[:, j]
                    emb_j = emb_vals[j]  # (B, RANK)
                    # for each rank f
                    for f in range(RANK):
                        # sum_emb[:, f] - emb_j[:, f]
                        diff = sum_emb[:, f] - emb_j[:, f]
                        # multiply by g_logit
                        contrib = g_logit * diff
                        np.add.at(g_emb[j, :, f], vals, contrib)

                # add L2 regularization
                g_linear += L2 * linear
                g_emb += L2 * emb
                # bias no L2? Usually yes, but we follow label-linear which applies L2 to weights only? label-linear applies L2 to W1 and W2. We'll apply to linear and emb.
                # bias we leave without L2.

                # Adam update
                t += 1
                # bias
                mb *= 0.9; mb += 0.1 * g_bias
                vb *= 0.999; vb += 0.001 * g_bias * g_bias
                bias[0] -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
                # linear
                ml *= 0.9; ml += 0.1 * g_linear
                vl *= 0.999; vl += 0.001 * g_linear * g_linear
                linear -= LR * (ml / (1 - 0.9 ** t)) / (np.sqrt(vl / (1 - 0.999 ** t)) + 1e-8)
                # emb
                me *= 0.9; me += 0.1 * g_emb
                ve *= 0.999; ve += 0.001 * g_emb * g_emb
                emb -= LR * (me / (1 - 0.9 ** t)) / (np.sqrt(ve / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    # magic: 0x464D4C31 ("FML1")
    # int32: magic, d, RANK, C
    # then for each class: bias (1 float32), linear (d*256 float32), emb (d*256*RANK float32)
    out = struct.pack("<4i", 0x464D4C31, d, RANK, C)
    for c in range(C):
        bias, linear, emb = params[c]
        out += bias.astype("<f4").tobytes()
        out += linear.astype("<f4").tobytes()
        out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], RANK = hd[2], C = hd[3];
    if (C != 2 || d != 14 || RANK <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + (long)C * (1L + (long)d * 256 * (1L + RANK)) * 4L;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    // class 0 then class 1
    const float *bias[2];
    const float *linear[2];
    const float *emb[2];
    for (int c = 0; c < C; c++) {
        bias[c] = p;
        p += 1;
        linear[c] = p;
        p += (long)d * 256;
        emb[c] = p;
        p += (long)d * 256 * RANK;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * RANK);
    float *sum_emb_sq = malloc(sizeof(float) * RANK);
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            logits[c] = bias[c][0];
            // linear part
            for (int j = 0; j < d; j++) {
                logits[c] += linear[c][(long)j * 256 + xi[j]];
            }
            // FM interaction
            memset(sum_emb, 0, sizeof(float) * RANK);
            memset(sum_emb_sq, 0, sizeof(float) * RANK);
            for (int j = 0; j < d; j++) {
                const float *e = emb[c] + ((long)j * 256 + xi[j]) * RANK;
                for (int f = 0; f < RANK; f++) {
                    float v = e[f];
                    sum_emb[f] += v;
                    sum_emb_sq[f] += v * v;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < RANK; f++) {
                inter += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
            }
            logits[c] += inter;
        }

        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```