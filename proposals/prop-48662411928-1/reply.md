```hypothesis
A CP (Canonical Polyadic) decomposition of the conditional probability tensor P(next_char | 16-byte context) factorizes the 17-way interaction into a sum of R rank-1 components. Each component is a product of per-position factors and an output factor, capturing high-order dependencies with O(16*65*R) parameters. With R=16 this yields ~17k parameters – far fewer than a full n-gram table – while the log-sum-exp inference is extremely fast (≈1300 FLOPs/item). The model is a latent-variable naive Bayes that can model non-linear context interactions better than linear models and interpolated Kneser-Ney, and its distributed representation should generalize better on the small Tinyshakespeare dataset. If dev accuracy ≤ 0.50 the factorization is insufficiently expressive.
```

```python
"""CP decomposition family for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x43504D44, d, C, R; float32 W_pos[d][C][R], W_out[C][R]."""
import json, math, struct, sys

import numpy as np

R = 16
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def logsumexp(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    return m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    class_chars = card["class_chars"]
    # map byte -> class index
    b2i = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        b2i[ord(ch)] = idx

    X_raw = records(sys.argv[2])
    y_raw = records(sys.argv[3])
    n = len(X_raw)
    X = np.zeros((n, d), dtype=np.int32)
    for i, rec in enumerate(X_raw):
        X[i] = b2i[np.frombuffer(rec, dtype=np.uint8)]
    y = np.array([b2i[r[0]] for r in y_raw], dtype=np.int32)

    rng = np.random.default_rng(SEED)
    # parameters: W_pos[d, C, R], W_out[C, R]
    W_pos = (rng.normal(0, 0.01, (d, C, R))).astype(np.float32)
    W_out = (rng.normal(0, 0.01, (C, R))).astype(np.float32)
    # Adam state
    m_pos, v_pos = np.zeros_like(W_pos), np.zeros_like(W_pos)
    m_out, v_out = np.zeros_like(W_out), np.zeros_like(W_out)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(xb)
            # forward: hidden[b, r] = sum_i W_pos[i, xb[b,i], r]
            hidden = np.zeros((B, R), dtype=np.float32)
            for i in range(d):
                hidden += W_pos[i, xb[:, i], :]
            # scores[b, c] = logsumexp_r (W_out[c, r] + hidden[b, r])
            scores = logsumexp(W_out[None, :, :] + hidden[:, None, :], axis=2)  # (B, C)
            lse = logsumexp(scores, axis=1, keepdims=True)
            logp = scores - lse
            # loss
            loss = -logp[np.arange(B), yb].mean()
            # gradients
            probs = np.exp(logp)  # (B, C)
            probs[np.arange(B), yb] -= 1.0  # dL/dscores
            # dL/dW_out[c, r] = sum_b probs[b, c] * softmax_r(W_out[c, r] + hidden[b, r])
            # compute Q[b, c, r] = softmax_r(W_out[c, r] + hidden[b, r])
            logQ = W_out[None, :, :] + hidden[:, None, :] - logsumexp(W_out[None, :, :] + hidden[:, None, :], axis=2, keepdims=True)
            Q = np.exp(logQ)  # (B, C, R)
            grad_W_out = np.einsum('bc,bcr->cr', probs, Q).astype(np.float32)
            # dL/dW_pos[i, x, r] = sum_{b: xb[b,i]=x} sum_c probs[b, c] * Q[b, c, r]
            grad_W_pos = np.zeros_like(W_pos)
            for i in range(d):
                for b in range(B):
                    x = xb[b, i]
                    grad_W_pos[i, x] += np.sum(probs[b, :, None] * Q[b], axis=0)
            # L2
            grad_W_out += L2 * W_out
            grad_W_pos += L2 * W_pos
            # Adam update
            t += 1
            for param, grad, m, v in [(W_out, grad_W_out, m_out, v_out),
                                      (W_pos, grad_W_pos, m_pos, v_pos)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # save weights
    magic = 0x43504D44
    out = struct.pack("<4i", magic, d, C, R)
    out += W_pos.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* CP decomposition inference: ./infer weights.bin in.rec N
 * Input: 16-byte records. Output: 1-byte class index per record. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x43504D44) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], R = hd[3];
    if (d != 16 || C != 65 || R != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * C * R + (long)C * R);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *W_pos = (const float *)(wb + 16);
    const float *W_out = W_pos + (long)d * C * R;

    /* hard-coded byte->class map from card.class_chars */
    int8_t b2i[256];
    for (int i = 0; i < 256; i++) b2i[i] = -1;
    const char *classes = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 65; i++) b2i[(unsigned char)classes[i]] = i;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = (float *)malloc(sizeof(float) * R);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(hidden, 0, sizeof(float) * R);
        for (int j = 0; j < d; j++) {
            int idx = b2i[xi[j]];
            if (idx < 0) { fprintf(stderr, "invalid byte %d at pos %d\n", xi[j], j); return 3; }
            const float *wp = W_pos + ((long)j * C + idx) * R;
            for (int r = 0; r < R; r++) hidden[r] += wp[r];
        }
        for (int c = 0; c < C; c++) {
            const float *wo = W_out + (long)c * R;
            float maxv = wo[0] + hidden[0];
            for (int r = 1; r < R; r++) {
                float v = wo[r] + hidden[r];
                if (v > maxv) maxv = v;
            }
            float sum = 0.0f;
            for (int r = 0; r < R; r++) sum += expf(wo[r] + hidden[r] - maxv);
            scores[c] = maxv + logf(sum);
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```