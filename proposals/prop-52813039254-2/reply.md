```hypothesis
Family: label-cnn1d (1D CNN with global max-pooling). The anomaly task has local temporal signatures (spikes, level shifts, frequency changes) that a small 1D convolution can capture better than per-byte linear features. A 16-filter, kernel-5 CNN over z-scored bytes adds only ~5k multiply-adds per record but provides translation-invariant pattern detection. If dev accuracy does not exceed label-linear by >0.5%, the extra complexity is not justified.
```
```python
"""label-cnn1d: 1D CNN with global max-pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-byte z-scoring -> Conv1d(K=16, kernel=5, stride=1, valid) -> ReLU -> GlobalMaxPool -> Linear(2).
Exported weights: magic 0x434E4E31, d, K, S, C; float32 T[d][256]; W_conv[K][S]; b_conv[K]; W_fc[K][C]; b_fc[C]."""
import json, math, struct, sys

import numpy as np

K = 16          # number of filters
S = 5           # kernel size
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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-byte z-scoring tables
    T = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        T[j] = ((np.arange(256) - mu) / sd).astype(np.float32)

    # initialize conv weights (He init for ReLU)
    W_conv = (rng.normal(0, math.sqrt(2.0 / S), (K, S)).astype(np.float32))
    b_conv = np.zeros(K, np.float32)
    # initialize fc weights
    W_fc = (rng.normal(0, math.sqrt(2.0 / K), (K, C)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # precompute z-scored training data
    Z = np.empty((X.shape[0], d), np.float32)
    for j in range(d):
        Z[:, j] = T[j, X[:, j]]

    n = Z.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = z.shape[0]
            # forward conv (valid, no padding) -> (bsz, L, K) where L = d - S + 1
            L = d - S + 1
            conv_out = np.zeros((bsz, L, K), np.float32)
            for k in range(K):
                for p in range(S):
                    conv_out[:, :, k] += z[:, p:p+L, None] * W_conv[k, p]
            conv_out += b_conv
            # ReLU
            h = np.maximum(conv_out, 0)
            # global max pool over time -> (bsz, K)
            pool = h.max(axis=1)
            # fc
            logits = pool @ W_fc + b_fc
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)  # (bsz, C)

            # backprop fc
            grad_W_fc = pool.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T  # (bsz, K)

            # backprop max-pool + ReLU
            # find max positions
            max_pos = h.argmax(axis=1)  # (bsz, K)
            grad_h = np.zeros_like(h)
            for i in range(bsz):
                for k in range(K):
                    grad_h[i, max_pos[i, k], k] = grad_pool[i, k]
            grad_h[h == 0] = 0  # ReLU gradient

            # backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for k in range(K):
                for p in range(S):
                    grad_W_conv[k, p] = np.sum(z[:, p:p+L] * grad_h[:, :, k]) + L2 * W_conv[k, p]
                grad_b_conv[k] = grad_h[:, :, k].sum()
            # (we don't need grad_z for input)

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, K, S, C)
    out += T.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0/1).
 * Weights layout: magic, d, K, S, C; T[d][256]; W_conv[K][S]; b_conv[K]; W_fc[K][C]; b_fc[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], S = hd[3], C = hd[4];
    int L = d - S + 1;
    long expected = 20L + 4L * ((long)d * 256 + (long)K * S + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *T = p; p += (long)d * 256;
    const float *W_conv = p; p += (long)K * S;
    const float *b_conv = p; p += K;
    const float *W_fc = p; p += (long)K * C;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * L * K);
    float *pool = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-scoring
        for (int j = 0; j < d; j++) z[j] = T[(long)j * 256 + xi[j]];

        // conv1d valid + ReLU
        for (int kk = 0; kk < K; kk++) {
            float bias = b_conv[kk];
            const float *w = W_conv + (long)kk * S;
            for (int l = 0; l < L; l++) {
                float sum = bias;
                for (int s = 0; s < S; s++) sum += z[l + s] * w[s];
                conv_out[(long)l * K + kk] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pool
        for (int kk = 0; kk < K; kk++) {
            float mx = -1e30f;
            for (int l = 0; l < L; l++) {
                float v = conv_out[(long)l * K + kk];
                if (v > mx) mx = v;
            }
            pool[kk] = mx;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int kk = 0; kk < K; kk++) sum += pool[kk] * W_fc[(long)kk * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```