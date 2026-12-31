```hypothesis
Family: label-cnn1d (1D CNN with 16 filters, kernel 3, global max pooling, linear head).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per‑byte model cannot capture; a small CNN with weight sharing across time should detect them with few parameters.
Failure: If dev accuracy does not exceed label‑linear by ≥0.5 % (absolute) the hypothesis is falsified.
```

```python
"""label-cnn1d: 1D CNN for fixed‑size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x434E4E31, d, C, F, K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
F, K = 16, 3  # filters, kernel size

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
    rng = np.random.default_rng(SEED)

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd).astype(np.float32)  # (n, d)

    # parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)

            # ----- forward -----
            B = x.shape[0]
            # conv1d with padding=1
            conv_out = np.zeros((B, F, d), np.float32)
            for f in range(F):
                for k in range(K):
                    shift = k - 1
                    if shift < 0:
                        conv_out[:, f, -shift:] += x[:, :shift] * conv_w[f, k]
                    elif shift > 0:
                        conv_out[:, f, :-shift] += x[:, shift:] * conv_w[f, k]
                    else:
                        conv_out[:, f, :] += x * conv_w[f, k]
            conv_out += conv_b.reshape(1, F, 1)
            relu_out = np.maximum(conv_out, 0)

            # global max pooling + argmax positions
            pool_out = relu_out.max(axis=2)          # (B, F)
            argmax_pos = relu_out.argmax(axis=2)     # (B, F)

            logits = pool_out @ fc_w + fc_b          # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # ----- loss & gradient -----
            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # fc gradients
            grad_fc_w = pool_out.T @ grad_logits
            grad_fc_b = grad_logits.sum(axis=0)

            # pool gradients (max pooling)
            grad_pool = grad_logits @ fc_w.T         # (B, F)
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    grad_relu[b, f, argmax_pos[b, f]] = grad_pool[b, f]

            # ReLU gradient
            grad_relu *= (conv_out > 0)

            # conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_relu.sum(axis=(0, 2))
            grad_x = np.zeros_like(x)

            for f in range(F):
                for k in range(K):
                    shift = k - 1
                    if shift < 0:
                        grad_conv_w[f, k] = np.sum(grad_relu[:, f, -shift:] * x[:, :shift])
                        grad_x[:, :shift] += grad_relu[:, f, -shift:] * conv_w[f, k]
                    elif shift > 0:
                        grad_conv_w[f, k] = np.sum(grad_relu[:, f, :-shift] * x[:, shift:])
                        grad_x[:, shift:] += grad_relu[:, f, :-shift] * conv_w[f, k]
                    else:
                        grad_conv_w[f, k] = np.sum(grad_relu[:, f, :] * x)
                        grad_x += grad_relu[:, f, :] * conv_w[f, k]

            # L2 regularization
            grad_conv_w += L2 * conv_w
            grad_fc_w += L2 * fc_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- export -----
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C, F, K)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 16 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4L * (d * 2 + F * K + F + F * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *sd = p; p += d;
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xnorm[64], conv_out[16][64], relu_out[16][64], pool_out[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++)
            xnorm[j] = (xi[j] - mean[j]) / sd[j];

        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < d)
                        acc += conv_w[f * K + kk] * xnorm[idx];
                }
                conv_out[f][t] = acc;
                relu_out[f][t] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++)
                if (relu_out[f][t] > mx) mx = relu_out[f][t];
            pool_out[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++)
                acc += pool_out[f] * fc_w[f * C + c];
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```