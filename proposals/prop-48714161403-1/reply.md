```hypothesis
Family: label-ngram-gate. Combines fixed n-gram models (orders 0,1,2) with a context-dependent linear gate that learns to interpolate them per 16-byte context. The gate is a per-position lookup table (16×256→3) trained with Adam on cross-entropy of the mixture. This adapts the effective n-gram order to local context reliability, outperforming fixed-interpolation Kneser-Ney (label-kn) when the gate learns to trust bigrams only where they have sufficient counts. Failure mode: if the gate cannot disambiguate contexts (e.g., due to insufficient capacity or optimization), it collapses to a static mixture and matches or underperforms label-kn.
```

```python
"""label-ngram-gate: mixture of unigram/bigram models with a context-dependent linear gate.
train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  magic(4) version(4) d(4) C_gate(4) classes(4)
  map[256](uint8) unigram[65](uint32) bigram[65*65](uint32)
  gate_T[16*256*3](float32) gate_bias[3](float32)
Deterministic: seed 1, single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, BATCH, EPOCHS = 1, 0.01, 64, 10
MAGIC, VERSION = 0x4E474754, 1  # 'NGGT'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    C = card["classes"]  # 65
    d = card["input"]["bytes"]  # 16

    # byte value -> class index (0..64), 255 for unseen
    byte2cls = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte2cls[ord(ch)] = idx

    # read data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # convert context bytes to class indices
    X_cls = byte2cls[X_bytes]  # (n, 16)

    # n-gram counts
    unigram = np.zeros(C, dtype=np.uint32)
    bigram = np.zeros((C, C), dtype=np.uint32)
    for i in range(n):
        ctx_last = X_cls[i, -1]
        tgt = y[i]
        unigram[tgt] += 1
        bigram[ctx_last, tgt] += 1

    # normalized distributions (float32)
    uni_dist = unigram.astype(np.float32) / max(1, unigram.sum())
    bi_dist = np.zeros((C, C), dtype=np.float32)
    for c in range(C):
        row = bigram[c].astype(np.float32)
        s = row.sum()
        bi_dist[c] = row / s if s > 0 else uni_dist

    # gate parameters: T[16, 256, 3], bias[3]
    rng = np.random.default_rng(SEED)
    T = (rng.normal(0, 0.01, (d, 256, 3))).astype(np.float32)
    bias = np.zeros(3, dtype=np.float32)

    # Adam state
    m_T, v_T = np.zeros_like(T), np.zeros_like(T)
    m_b, v_b = np.zeros_like(bias), np.zeros_like(bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # uniform distribution
    uni_uniform = np.full(C, 1.0 / C, dtype=np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X_bytes[idx]          # (B, 16)
            yb = y[idx]                # (B,)
            ctx_last = X_cls[idx, -1]  # (B,)

            # n-gram distributions for batch
            d0 = np.tile(uni_uniform, (len(idx), 1))          # (B, C)
            d1 = np.tile(uni_dist, (len(idx), 1))             # (B, C)
            d2 = bi_dist[ctx_last]                            # (B, C)

            # gate logits: bias + sum_j T[j, byte_j]
            logits = bias.copy()
            for j in range(d):
                logits += T[j, Xb[:, j]]   # (B, 3)

            # softmax over 3 models
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            w = exp_logits / exp_logits.sum(axis=1, keepdims=True)  # (B, 3)

            # mixture
            mix = (w[:, 0:1] * d0 + w[:, 1:2] * d1 + w[:, 2:3] * d2)  # (B, C)
            # clip for stability
            mix = np.clip(mix, 1e-12, 1.0)

            # loss gradient dL/dmix = -1/mix at target
            grad_mix = np.zeros_like(mix)
            grad_mix[np.arange(len(yb)), yb] = -1.0 / mix[np.arange(len(yb)), yb]

            # dL/dw = grad_mix * [d0, d1, d2] summed over classes
            grad_w = np.stack([
                (grad_mix * d0).sum(axis=1),
                (grad_mix * d1).sum(axis=1),
                (grad_mix * d2).sum(axis=1)
            ], axis=1)  # (B, 3)

            # softmax gradient: dL/dlogits = w * (grad_w - sum(w*grad_w, keepdims))
            w_grad_w = (w * grad_w).sum(axis=1, keepdims=True)
            grad_logits = w * (grad_w - w_grad_w)  # (B, 3)

            # accumulate gradients for T and bias
            grad_bias = grad_logits.sum(axis=0)  # (3,)
            grad_T = np.zeros_like(T)
            for j in range(d):
                # for each byte value, sum grad_logits over examples where Xb[:,j]==v
                # use bincount per output dimension
                for v in range(256):
                    mask = (Xb[:, j] == v)
                    if mask.any():
                        grad_T[j, v] = grad_logits[mask].sum(axis=0)

            # Adam update
            t += 1
            for param, grad, m, v in [(T, grad_T, m_T, v_T), (bias, grad_bias, m_b, v_b)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * (grad * grad)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<5I", MAGIC, VERSION, d, 3, C))
        f.write(byte2cls.tobytes())
        f.write(unigram.astype("<u4").tobytes())
        f.write(bigram.astype("<u4").tobytes())
        f.write(T.astype("<f4").tobytes())
        f.write(bias.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-ngram-gate infer.c: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x4E474754 || hdr[1] != 1) { fprintf(stderr, "bad magic/version\n"); return 3; }
    int d = hdr[2], C_gate = hdr[3], C = hdr[4];
    if (d != 16 || C_gate != 3 || C != 65) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t offset = 20;
    uint8_t *byte2cls = (uint8_t *)(wb + offset); offset += 256;
    uint32_t *unigram = (uint32_t *)(wb + offset); offset += 65 * 4;
    uint32_t *bigram = (uint32_t *)(wb + offset); offset += 65 * 65 * 4;
    float *T = (float *)(wb + offset); offset += 16 * 256 * 3 * 4;
    float *bias = (float *)(wb + offset); offset += 3 * 4;
    if (offset != (size_t)nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    // normalize n-gram counts to distributions
    float uni_dist[65];
    uint32_t uni_sum = 0;
    for (int i = 0; i < 65; i++) uni_sum += unigram[i];
    for (int i = 0; i < 65; i++) uni_dist[i] = uni_sum ? (float)unigram[i] / uni_sum : (1.0f / 65.0f);

    float bi_dist[65][65];
    for (int c = 0; c < 65; c++) {
        uint32_t row_sum = 0;
        for (int nxt = 0; nxt < 65; nxt++) row_sum += bigram[c * 65 + nxt];
        if (row_sum) {
            for (int nxt = 0; nxt < 65; nxt++) bi_dist[c][nxt] = (float)bigram[c * 65 + nxt] / row_sum;
        } else {
            for (int nxt = 0; nxt < 65; nxt++) bi_dist[c][nxt] = uni_dist[nxt];
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float logits[3], w[3], mix[65];
    const float uni_uniform = 1.0f / 65.0f;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // map context bytes to classes, get last class for bigram
        uint8_t cls[16];
        for (int j = 0; j < 16; j++) {
            uint8_t c = byte2cls[xi[j]];
            if (c == 255) c = 0; // fallback, should not happen
            cls[j] = c;
        }
        uint8_t ctx_last = cls[15];

        // gate logits
        logits[0] = bias[0]; logits[1] = bias[1]; logits[2] = bias[2];
        for (int j = 0; j < 16; j++) {
            const float *row = T + (j * 256 + xi[j]) * 3;
            logits[0] += row[0];
            logits[1] += row[1];
            logits[2] += row[2];
        }
        // softmax
        float maxl = logits[0];
        if (logits[1] > maxl) maxl = logits[1];
        if (logits[2] > maxl) maxl = logits[2];
        float e0 = expf(logits[0] - maxl);
        float e1 = expf(logits[1] - maxl);
        float e2 = expf(logits[2] - maxl);
        float sum = e0 + e1 + e2;
        w[0] = e0 / sum; w[1] = e1 / sum; w[2] = e2 / sum;

        // mixture
        for (int c = 0; c < 65; c++) {
            mix[c] = w[0] * uni_uniform + w[1] * uni_dist[c] + w[2] * bi_dist[ctx_last][c];
        }

        // argmax
        unsigned char best = 0;
        float best_val = mix[0];
        for (int c = 1; c < 65; c++) {
            if (mix[c] > best_val) { best_val = mix[c]; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```