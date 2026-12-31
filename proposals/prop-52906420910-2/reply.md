```hypothesis
Family: label-conv1d – a tiny 1D CNN with global max‑pooling. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a few learned filters can detect them better than per‑sample linear weights. The model has ~100 parameters (8 filters of length 5, plus a 2‑class linear head) and runs in a few hundred multiply‑adds per item. If dev accuracy does not exceed label‑linear, it means the anomalies are not more separable by local convolution than by per‑sample statistics.
```

```python
"""label-conv1d: 1D convolution + global max‑pool + linear head for fixed‑size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single‑thread, stdlib+numpy only.
Weights format (little‑endian):
  int32 magic=0x434F4E56 ('CONV'), d, K, L, C
  float32 mean, std
  float32 conv_W[K*L], conv_b[K]
  float32 linear_W[K*C], linear_b[C]
"""
import json, math, struct, sys

import numpy as np

# Hyper‑parameters
K = 8          # number of filters
L = 5          # filter length
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Global normalisation
    mean = X_bytes.mean()
    std = X_bytes.std() or 1.0
    X = ((X_bytes - mean) / std).astype(np.float32)   # (n, d)

    rng = np.random.default_rng(SEED)

    # Xavier init
    scale = math.sqrt(6.0 / (L + K))
    conv_W = (rng.uniform(-1, 1, (K, L)) * scale).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    scale2 = math.sqrt(6.0 / (K + C))
    linear_W = (rng.uniform(-1, 1, (K, C)) * scale2).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, linear_W, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    T = d - L + 1  # conv output length

    def forward(batch_X):
        # batch_X: (B, d)
        B = batch_X.shape[0]
        # Convolution: (B, K, T)
        conv_out = np.zeros((B, K, T), np.float32)
        for k in range(K):
            for l in range(L):
                conv_out[:, k, :] += batch_X[:, l:l+T] * conv_W[k, l]
            conv_out[:, k, :] += conv_b[k]
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.max(axis=2)          # (B, K)
        logits = pool_out @ linear_W + linear_b   # (B, C)
        return conv_out, relu_out, pool_out, logits

    def softmax_cross_entropy(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(labels)), labels] -= 1.0
        grad /= len(labels)
        return loss, grad.astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_X, batch_y = X[idx], y[idx]
            conv_out, relu_out, pool_out, logits = forward(batch_X)
            loss, dlogits = softmax_cross_entropy(logits, batch_y)

            # Backprop
            dlinear_W = pool_out.T @ dlogits + L2 * linear_W
            dlinear_b = dlogits.sum(axis=0)
            dpool = dlogits @ linear_W.T                       # (B, K)
            drelu = np.zeros_like(relu_out)
            # max‑pool gradient: route to the max position
            for k in range(K):
                max_pos = relu_out[:, k, :].argmax(axis=1)
                for b in range(len(batch_y)):
                    drelu[b, k, max_pos[b]] = dpool[b, k]
            drelu[relu_out <= 0] = 0.0
            dconv_W = np.zeros_like(conv_W)
            dconv_b = np.zeros_like(conv_b)
            for k in range(K):
                for l in range(L):
                    dconv_W[k, l] = (batch_X[:, l:l+T] * drelu[:, k, :]).sum(axis=(0,1))
                dconv_W[k] += L2 * conv_W[k]
                dconv_b[k] = drelu[:, k, :].sum()

            grads = [dconv_W, dconv_b, dlinear_W, dlinear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, K, L, C)
    body = (
        np.array([mean, std], dtype=np.float32).tobytes() +
        conv_W.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        linear_W.astype("<f4").tobytes() +
        linear_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: one byte class (0 or 1). */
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
    uint8_t *wdata = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wdata;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C != 2 || d <= 0 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad dims\n"); return 3; }
    int T = d - L + 1;
    size_t expected = 20 + 2*4 + (size_t)K*L*4 + (size_t)K*4 + (size_t)K*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wdata + 20);
    float mean = ptr[0], std = ptr[1]; ptr += 2;
    const float *conv_W = ptr; ptr += (size_t)K * L;
    const float *conv_b = ptr; ptr += K;
    const float *linear_W = ptr; ptr += (size_t)K * C;
    const float *linear_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input_f = malloc(d * sizeof(float));
    float *conv_out = malloc((size_t)K * T * sizeof(float));
    float *pool_max = malloc(K * sizeof(float));
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) input_f[j] = (xi[j] - mean) / std;

        // Convolution + ReLU, track max per filter
        for (int f = 0; f < K; f++) pool_max[f] = -INFINITY;
        for (int t = 0; t < T; t++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                const float *w = conv_W + f * L;
                for (int l = 0; l < L; l++) sum += input_f[t + l] * w[l];
                if (sum < 0) sum = 0;
                if (sum > pool_max[f]) pool_max[f] = sum;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = linear_b[c];
            for (int f = 0; f < K; f++) s += pool_max[f] * linear_W[f * C + c];
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```