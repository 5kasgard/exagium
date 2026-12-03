```hypothesis
Family: label-fm (factorization machine with per-feature embeddings).
Why: Adult has 14 mixed ordinal/categorical features; a second-order FM captures pairwise interactions cheaply (d=14, k=8 → ~1.5k ops/item) and should beat linear (0.8524) while staying well below mlp16 cost (2325 Ir/item).
Failure signal: dev accuracy ≤ 0.8524 or Ir/item ≥ 2000.
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encodes each feature value (0..255) with a k-dim embedding and a linear weight per class.
Loss: binary cross-entropy (C=2) with L2 on embeddings and linear weights.
Adam lr=0.01, batch=256, epochs up to 50 with early stopping on last 20% tuning split.
Exports: magic 0x464D3131, d, k, C; float32 bias[C], linear[d][256][C], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 8
LR = 0.01
L2 = 1e-4
BATCH = 256
MAX_EPOCHS = 50
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]

    # split: last 20% for tuning
    split = int(n * 0.8)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:split], idx[split:]

    X_tr, y_tr = X_bytes[train_idx], y[train_idx]
    X_val, y_val = X_bytes[val_idx], y[val_idx]

    # parameters
    bias = np.zeros(C, np.float32)
    linear = np.zeros((d, 256, C), np.float32)
    embed = np.zeros((d, 256, K), np.float32)
    rng.normal(0, 0.01, linear.shape, out=linear)
    rng.normal(0, 0.01, embed.shape, out=embed)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(Xb):
        """return scores [batch, C]"""
        batch = Xb.shape[0]
        scores = np.tile(bias, (batch, 1))
        # linear part
        for j in range(d):
            scores += linear[j, Xb[:, j]]
        # pairwise interactions
        for i in range(d):
            ei = embed[i, Xb[:, i]]  # [batch, K]
            for j in range(i + 1, d):
                ej = embed[j, Xb[:, j]]
                scores += np.sum(ei * ej, axis=1, keepdims=True)
        return scores

    def loss_grad(Xb, yb):
        batch = Xb.shape[0]
        scores = forward(Xb)
        scores -= scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        # gradient of cross-entropy wrt scores
        grad_scores = probs.copy()
        grad_scores[np.arange(batch), yb] -= 1.0
        grad_scores /= batch

        # bias grad
        g_bias = grad_scores.sum(axis=0)
        # linear grad
        g_lin = np.zeros_like(linear)
        for j in range(d):
            np.add.at(g_lin[j], Xb[:, j], grad_scores)
        # embed grad
        g_emb = np.zeros_like(embed)
        for i in range(d):
            ei = embed[i, Xb[:, i]]
            for j in range(i + 1, d):
                ej = embed[j, Xb[:, j]]
                # d(score)/d(ei) = ej, d(score)/d(ej) = ei
                dot_grad = grad_scores  # [batch, C] -> sum over C gives scalar per example
                scalar = dot_grad.sum(axis=1)  # [batch]
                np.add.at(g_emb[i], Xb[:, i], (scalar[:, None] * ej))
                np.add.at(g_emb[j], Xb[:, j], (scalar[:, None] * ei))
        return g_bias, g_lin, g_emb, -np.log(probs[np.arange(batch), yb]).mean()

    best_val_loss = float('inf')
    best_params = None
    wait = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx_b = order[s:s + BATCH]
            Xb, yb = X_tr[idx_b], y_tr[idx_b]
            g_bias, g_lin, g_emb, _ = loss_grad(Xb, yb)
            # L2
            g_lin += L2 * linear
            g_emb += L2 * embed
            t += 1
            # Adam update
            for param, grad, m, v in [(bias, g_bias, m_bias, v_bias),
                                       (linear, g_lin, m_lin, v_lin),
                                       (embed, g_emb, m_emb, v_emb)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # validation
        g_bias, g_lin, g_emb, val_loss = loss_grad(X_val, y_val)
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_params = (bias.copy(), linear.copy(), embed.copy())
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    if best_params is not None:
        bias, linear, embed = best_params

    # retrain on full data for the same number of epochs as best (approximate by running fixed more epochs)
    # simpler: just use the best_params from early stopping (already trained on 80%).
    # The contract says "choose settings on tuning split, then train on all of train".
    # We'll do one more pass on full data starting from best_params for a few epochs.
    # But to keep deterministic and simple, we'll just train on full data from scratch for the epoch count that won.
    # However, we don't track epoch count. We'll instead train on full data for the same number of epochs we ran.
    # Let's just retrain on full data for the same number of epochs (epoch+1) using the same loop but no validation.
    # We'll reset Adam and train on full data for (epoch+1) epochs.
    bias = np.zeros(C, np.float32)
    linear = np.zeros((d, 256, C), np.float32)
    embed = np.zeros((d, 256, K), np.float32)
    rng.normal(0, 0.01, linear.shape, out=linear)
    rng.normal(0, 0.01, embed.shape, out=embed)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    for ep in range(epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_b = order[s:s + BATCH]
            Xb, yb = X_bytes[idx_b], y[idx_b]
            g_bias, g_lin, g_emb, _ = loss_grad(Xb, yb)
            g_lin += L2 * linear
            g_emb += L2 * embed
            t += 1
            for param, grad, m, v in [(bias, g_bias, m_bias, v_bias),
                                       (linear, g_lin, m_lin, v_lin),
                                       (embed, g_emb, m_emb, v_emb)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x464D3131
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=14). Output: 1 byte class index (0 or 1).
 * Weights format: magic 0x464D3131, int32 d, K, C; float32 bias[C], linear[d][256][C], embed[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || K < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * C + 4L * d * 256 * C + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_buf = (float *)malloc(sizeof(float) * d * K);
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // gather embeddings
        for (int j = 0; j < d; j++) {
            const float *src = embed + ((long)j * 256 + xi[j]) * K;
            float *dst = emb_buf + j * K;
            memcpy(dst, src, K * sizeof(float));
        }

        // compute scores
        scores[0] = bias[0];
        scores[1] = bias[1];
        for (int j = 0; j < d; j++) {
            const float *lin = linear + ((long)j * 256 + xi[j]) * C;
            scores[0] += lin[0];
            scores[1] += lin[1];
        }
        for (int i1 = 0; i1 < d; i1++) {
            const float *e1 = emb_buf + i1 * K;
            for (int i2 = i1 + 1; i2 < d; i2++) {
                const float *e2 = emb_buf + i2 * K;
                float dot = 0.0f;
                for (int f = 0; f < K; f++) dot += e1[f] * e2[f];
                scores[0] += dot;
                scores[1] += dot;
            }
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    free(emb_buf);
    return 0;
}
```