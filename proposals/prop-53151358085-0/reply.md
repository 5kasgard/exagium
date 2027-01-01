```hypothesis
label-proto: Discriminative prototype classifier with 3 prototypes/class (30 total). Learns prototypes in z-scored pixel space via gradient descent on logsumexp-per-class loss. Inference: 30 dot products via precomputed per-pixel lookup tables (same cost as label-linear ~5000 insn/item), picks nearest prototype's class. Expected dev accuracy >0.98 (beats GBT 0.979). Failure if prototypes collapse or linear encoding insufficient for non-linear boundaries.
```
```python
"""label-proto: Prototype classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), stdlib+numpy only. Learns P prototypes (3 per class)
in z-scored input space by minimizing cross-entropy over logsumexp-per-class scores.
Exports table-family format with magic 0x50524F54: d, P, C; T[d][256][P], b1[P], cls[P]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
PROTOS_PER_CLASS = 3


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
    P = PROTOS_PER_CLASS * C
    rng = np.random.default_rng(SEED)

    # Encode: z-score per pixel (all ordinal)
    mu = np.zeros(d, np.float64)
    sd = np.ones(d, np.float64)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu[j] = v.mean()
        sd[j] = v.std() or 1.0
    # Encoded dimension = d (one per pixel)
    Z = ((X.astype(np.float64) - mu) / sd).astype(np.float32)  # (n, d)

    # Initialize prototypes: class means in encoded space + noise
    W1 = np.zeros((d, P), np.float32)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            center = Z[mask].mean(axis=0)
        else:
            center = np.zeros(d, np.float32)
        for k in range(PROTOS_PER_CLASS):
            idx = c * PROTOS_PER_CLASS + k
            W1[:, idx] = center + rng.normal(0, 0.01, d).astype(np.float32)
    b1 = np.zeros(P, np.float32)
    proto_class = np.array([c for c in range(C) for _ in range(PROTOS_PER_CLASS)], dtype=np.uint8)

    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Z.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            m = len(yy)
            # Scores: (m, P)
            scores = z @ W1 + b1
            # Logsumexp per class
            logits = np.full((m, C), -1e30, np.float32)
            for c in range(C):
                proto_idx = np.where(proto_class == c)[0]
                if len(proto_idx) == 0:
                    continue
                sc = scores[:, proto_idx]
                mx = sc.max(axis=1, keepdims=True)
                lse = mx.ravel() + np.log(np.exp(sc - mx).sum(axis=1))
                logits[:, c] = lse
            # Cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yy] -= 1.0
            probs /= m
            # Backprop to scores
            grad_scores = np.zeros((m, P), np.float32)
            for c in range(C):
                proto_idx = np.where(proto_class == c)[0]
                if len(proto_idx) == 0:
                    continue
                sc = scores[:, proto_idx]
                mx = sc.max(axis=1, keepdims=True)
                exp_sc = np.exp(sc - mx)
                sum_exp = exp_sc.sum(axis=1, keepdims=True)
                softmax_proto = exp_sc / sum_exp  # (m, K_c)
                # d(lse)/dsc = softmax_proto
                grad_scores[:, proto_idx] = probs[:, c:c+1] * softmax_proto
            # Gradients
            grad_W1 = z.T @ grad_scores + L2 * W1
            grad_b1 = grad_scores.sum(axis=0)
            grads = [grad_W1.astype(np.float32), grad_b1.astype(np.float32)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables T[j][val][p] = encoded_val * W1[j, p]
    # encoded_val = (val - mu[j]) / sd[j]
    T = np.zeros((d, 256, P), np.float32)
    for j in range(d):
        enc_vals = (np.arange(256, dtype=np.float32) - mu[j]) / sd[j]
        T[j] = enc_vals[:, None] * W1[j, None, :]
    # Bias adjustment: b1 already includes learned bias; no extra constant needed
    # since score_p = sum_j T[j, x_j, p] + b1[p] = dot(encoded_x, W1[:,p]) + b1[p]

    # Pack weights: magic, d, P, C; T[d][256][P], b1[P], proto_class[P]
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, P, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += proto_class.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Prototype classifier with per-pixel lookup tables. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d <= 0 || P <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 * P + 4L * P + P;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(wb + 16);
    const float *b1 = (const float *)(wb + 16 + 4L * d * 256 * P);
    const unsigned char *proto_class = wb + 16 + 4L * d * 256 * P + 4L * P;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * P);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, b1, P * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * P;
            for (int p = 0; p < P; p++) scores[p] += t[p];
        }
        unsigned char best_proto = 0;
        for (int p = 1; p < P; p++) if (scores[p] > scores[best_proto]) best_proto = (unsigned char)p;
        unsigned char best_class = proto_class[best_proto];
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```