```hypothesis
Factorization Machine (FM) with k=8 latent factors captures pairwise feature interactions crucial for tabular data (e.g., education×occupation, age×hours) while staying lightweight. The linear term matches label-linear's expressivity; the interaction term adds O(d·k) parameters and O(d·k) inference cost. Expect ~0.858 dev accuracy (beating label-linear's 0.852) at ~1200 Ir/item (under 2× label-linear). If dev accuracy ≤0.853 or Ir/item ≥2500, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via k-dim embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: magic 0x464D5442, d, k, C; float32 w0, W_lin[d][256], V[d][256][k], b[C] (C=2)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2_LIN, L2_EMB, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-3, 256, 600000, 100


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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # params: w0 (scalar), W_lin[d,256], V[d,256,k], b[C]
    w0 = np.array(0.0, np.float32)
    W_lin = np.zeros((d, 256), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)

    n = X.shape[0]
    steps_per_epoch = max(1, n // BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(max_steps):
        idx = rng.permutation(n)[:BATCH]
        x, yy = X[idx], y[idx]
        bs = x.shape[0]

        # forward: w0 + sum_j W_lin[j, x_j] + 0.5 * sum_f ( (sum_j V[j, x_j, f])^2 - sum_j V[j, x_j, f]^2 )
        lin = w0 + np.sum(W_lin[np.arange(d), x.T], axis=0)  # [bs]
        Vx = V[np.arange(d), x.T]  # [d, bs, k]
        sum_V = np.sum(Vx, axis=0)  # [bs, k]
        sum_V2 = np.sum(Vx * Vx, axis=0)  # [bs, k]
        inter = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)  # [bs]
        logits = lin + inter + b  # [bs] + [C] -> broadcast to [bs, C]? wait b is [C], need to add per class
        # Actually for binary C=2, we need logits per class. Let's do: linear and inter are shared, b is per class.
        # So score_c = w0 + lin_part + inter_part + b_c
        # For multi-class, we'd need class-specific W and V, but for binary we can do single output.
        # Simpler: treat as binary logistic with single logit, then sigmoid. But label-linear uses softmax over C.
        # Let's follow label-linear: compute scores for each class. For FM, typically binary uses one logit.
        # To match the interface, we'll compute 2 logits: logit_0 = 0 (reference), logit_1 = w0 + lin + inter.
        # Then softmax gives P(y=1) = sigmoid(logit_1). Equivalent.
        # But the weights format expects C outputs. Let's do: shared w0, W_lin, V, but class-specific bias b[C].
        # Actually standard FM for multi-class: factorize per class. But for binary, one set of factors is fine.
        # I'll compute score for class 1, class 0 gets 0, then softmax. Or better: two separate linear/interaction?
        # Given C=2 for this task, let's do binary logistic with single output, then convert to 2-class softmax.
        # But the infer.c expects C logits. Let's output logits = [0, score] so argmax works.
        # Simpler: keep b[C], and compute logits_c = w0 + lin + inter + b_c. Since lin, inter shared, this is just bias shift.
        # That's fine for binary. For multi-class it's weak but C=2 here.
        logits = (w0 + lin + inter)[:, None] + b[None, :]  # [bs, C]

        # softmax + cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(bs), yy] -= 1.0
        grad_logits = probs / bs  # [bs, C]

        # gradients
        grad_w0 = np.sum(grad_logits)  # scalar
        grad_b = np.sum(grad_logits, axis=0)  # [C]

        # linear grad: for each feature j, value v, sum over batch where x_j=v of grad_logits sum over classes
        # Actually grad of logits wrt W_lin[j,v] is 1 for each sample with x_j=v, times grad_logits sum_c
        grad_logits_sum = np.sum(grad_logits, axis=1)  # [bs]
        grad_W = np.zeros_like(W_lin)
        for j in range(d):
            np.add.at(grad_W[j], x[:, j], grad_logits_sum)

        # embedding grad: for V[j,v,f]
        # inter = 0.5 * sum_f (sum_j V_jf)^2 - 0.5 * sum_f sum_j V_jf^2
        # d inter / d V[j,v,f] = (sum_{j'} V[j',x_j',f]) - V[j,v,f]
        # = sum_V[:,f] - Vx[j,:,f]
        grad_V = np.zeros_like(V)
        for f in range(K):
            sum_V_f = sum_V[:, f]  # [bs]
            for j in range(d):
                # grad for this feature-factor
                g = grad_logits_sum * (sum_V_f - Vx[j, :, f])  # [bs]
                np.add.at(grad_V[j, :, f], x[:, j], g)

        # L2 regularization
        grad_W += L2_LIN * W_lin
        grad_V += L2_EMB * V
        grad_b += L2_LIN * b  # small reg on bias
        # w0 no reg

        # Adam update
        t += 1
        # w0
        m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
        v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
        w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

        # W_lin
        m_W = beta1 * m_W + (1 - beta1) * grad_W
        v_W = beta2 * v_W + (1 - beta2) * grad_W * grad_W
        W_lin -= LR * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)

        # V
        m_V = beta1 * m_V + (1 - beta1) * grad_V
        v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
        V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

        # b
        m_b = beta1 * m_b + (1 - beta1) * grad_b
        v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b
        b -= LR * (m_b / (1 - beta1 ** t)) / (np.sqrt(v_b / (1 - beta2 ** t)) + eps)

    # export weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D5442, d, K, C)
    out += struct.pack("<f", w0)
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax over C). */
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W_lin = p + 1;
    const float *V = W_lin + (long)d * 256;
    const float *b = V + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V2 = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // linear part
        float lin = w0;
        for (int j = 0; j < d; j++) lin += W_lin[(long)j * 256 + xi[j]];

        // interaction part
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V2[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *vj = V + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float v = vj[f];
                sum_V[f] += v;
                sum_V2[f] += v * v;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += 0.5f * (sum_V[f] * sum_V[f] - sum_V2[f]);

        // scores per class
        for (int c = 0; c < C; c++) scores[c] = lin + inter + b[c];

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```