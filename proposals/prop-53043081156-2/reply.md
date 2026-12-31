```hypothesis
Family: label-maxout (grouped maxout with K pieces per class).
Why: Maxout models convex piecewise-linear boundaries per class without dead neurons,
well-suited for structured pixel data; lookup-table inference stays fast (O(d*K*C)).
Failure: dev accuracy ≤ 0.9864 (label-mlp2l) at ≥ 35k Ir/item, or ≤ 0.9791 (label-gbdt) at any cost.
```
```python
"""label-maxout: grouped maxout with K linear pieces per class.
python3 -s -P train.py card.json train.in train.key weights.bin
Export: magic 0x4F58414D, d, K, C; float32 T[d][256][K*C], b1[K*C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Build per-byte encoding (z-score for ordinal)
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

    # Z-scored design matrix (n x d)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape
    assert k == d

    W = K * C
    # Xavier init for linear pieces
    W1 = (rng.uniform(-1, 1, (k, W)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(W, np.float32)

    state_m = np.zeros_like(W1)
    state_v = np.zeros_like(W1)
    state_m_b = np.zeros_like(b1)
    state_v_b = np.zeros_like(b1)
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            m = len(yy)

            # Forward: scores per piece (m x W), reshape to (m, C, K), max over K -> (m, C)
            logits_all = z @ W1 + b1  # (m, W)
            logits_pieces = logits_all.reshape(m, C, K)  # (m, C, K)
            winners = logits_pieces.argmax(axis=2)  # (m, C)
            logits = logits_pieces.max(axis=2)  # (m, C)

            # Softmax + CE gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yy] -= 1.0
            grad_logits = (probs / m).astype(np.float32)  # (m, C)

            # Backprop to pieces: only winner gets gradient
            grad_pieces = np.zeros((m, C, K), dtype=np.float32)
            grad_pieces[np.arange(m)[:, None], np.arange(C)[None, :], winners] = grad_logits
            grad_pieces = grad_pieces.reshape(m, W)  # (m, W)

            # Gradients for W1, b1
            gr_W1 = z.T @ grad_pieces + L2 * W1
            gr_b1 = grad_pieces.sum(axis=0)

            # Adam update
            t += 1
            for param, grad, m_arr, v_arr in [(W1, gr_W1, state_m, state_v), (b1, gr_b1, state_m_b, state_v_b)]:
                m_arr *= 0.9; m_arr += 0.1 * grad
                v_arr *= 0.999; v_arr += 0.001 * grad * grad
                m_hat = m_arr / (1 - 0.9 ** t)
                v_hat = v_arr / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export lookup tables: T[j][v][w] = enc[j][v] * W1[j, w] summed over encoded dim (1 for ordinal)
    T_list = []
    off = 0
    for E in enc:
        # E is (256, e_dim), W1 slice is (e_dim, W)
        T_list.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    T = np.stack(T_list, axis=0).astype("<f4")  # (d, 256, W)

    magic = 0x4F58414D  # 'MAXO' little-endian
    out = struct.pack("<4i", magic, d, K, C)
    out += T.tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-maxout inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax over C classes, each max over K pieces). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x4F58414D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3], W = K * C;
    if (C < 1 || C > 256 || K < 1 || K > 256 || d < 1 || d > 1024 ||
        nw != 16 + 4L * ((long)d * 256 * W + W)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(acc, b1, sizeof(float) * W);
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        for (int c = 0; c < C; c++) {
            float best = acc[c * K];
            for (int kk = 1; kk < K; kk++) {
                float v = acc[c * K + kk];
                if (v > best) best = v;
            }
            scores[c] = best;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```