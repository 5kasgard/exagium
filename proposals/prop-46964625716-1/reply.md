```hypothesis
Family: label-tcn (Temporal Convolutional Network with dilated convolutions). A 1D CNN over learned byte embeddings uses dilated convolutions (d=1,2,4) to capture long-range dependencies in the 16-byte context with few parameters. Weight sharing across positions and hierarchical receptive fields should generalize better than Kneser-Ney on sparse high-order n-grams. If dev accuracy ≤ 0.5157, the inductive bias of local convolutions is insufficient for this character-level task.
```

```python
"""label-tcn: Temporal Convolutional Network for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(256->16) -> Conv1D(64,k=3,d=1,ReLU) -> Conv1D(64,k=3,d=2,ReLU) -> Conv1D(64,k=3,d=4,ReLU)
-> GlobalAvgPool -> Dense(65). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x54434E31, d=16, E=16, F=64, C=65; float32 arrays in order:
emb[256*E], w1[F*E*3], b1[F], w2[F*F*3], b2[F], w3[F*F*3], b3[F], w_out[C*F], b_out[C]."""
import json, math, struct, sys

import numpy as np

E, F, C = 16, 64, 65
K = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel, dilation):
    """x: (N, L, C_in) -> (N, L, C_in*kernel) with zero padding to keep length."""
    N, L, C_in = x.shape
    pad = (kernel - 1) * dilation // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode='constant')
    cols = np.zeros((N, L, C_in * kernel), dtype=np.float32)
    for k in range(kernel):
        idx = k * dilation
        cols[:, :, k*C_in:(k+1)*C_in] = xp[:, idx:idx+L, :]
    return cols


def conv1d_forward(x, w, b, dilation):
    """x: (N, L, C_in), w: (C_out, C_in, K), b: (C_out) -> (N, L, C_out)"""
    N, L, C_in = x.shape
    C_out = w.shape[0]
    col = im2col(x, K, dilation)  # (N, L, C_in*K)
    w_flat = w.reshape(C_out, -1).T  # (C_in*K, C_out)
    out = col @ w_flat + b  # (N, L, C_out)
    return out


def conv1d_backward(x, w, b, dilation, grad_out):
    """grad_out: (N, L, C_out) -> grad_x (N, L, C_in), grad_w (C_out, C_in, K), grad_b (C_out)"""
    N, L, C_in = x.shape
    C_out = w.shape[0]
    col = im2col(x, K, dilation)  # (N, L, C_in*K)
    w_flat = w.reshape(C_out, -1)  # (C_out, C_in*K)
    grad_b = grad_out.sum(axis=(0, 1))
    grad_w_flat = grad_out.transpose(0, 2, 1) @ col  # (N, C_out, L) @ (N, L, C_in*K) -> sum over N -> (C_out, C_in*K)
    grad_w = grad_w_flat.sum(axis=0).reshape(C_out, C_in, K)
    grad_col = grad_out @ w_flat  # (N, L, C_in*K)
    # fold back grad_col to grad_x
    pad = (K - 1) * dilation // 2
    grad_xp = np.zeros((N, L + 2*pad, C_in), dtype=np.float32)
    for k in range(K):
        idx = k * dilation
        grad_xp[:, idx:idx+L, :] += grad_col[:, :, k*C_in:(k+1)*C_in]
    grad_x = grad_xp[:, pad:pad+L, :]
    return grad_x, grad_w, grad_b


def global_avg_pool_forward(x):
    return x.mean(axis=1), x.shape[1]


def global_avg_pool_backward(grad_out, L):
    N, C = grad_out.shape
    return np.broadcast_to(grad_out[:, None, :] / L, (N, L, C))


def dense_forward(x, w, b):
    return x @ w.T + b


def dense_backward(x, w, b, grad_out):
    grad_w = grad_out.T @ x
    grad_b = grad_out.sum(axis=0)
    grad_x = grad_out @ w
    return grad_x, grad_w, grad_b


def softmax_cross_entropy_grad(logits, y):
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # params
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    w1 = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    w2 = (rng.uniform(-1, 1, (F, F, K)) * math.sqrt(6.0 / (F * K))).astype(np.float32)
    b2 = np.zeros(F, np.float32)
    w3 = (rng.uniform(-1, 1, (F, F, K)) * math.sqrt(6.0 / (F * K))).astype(np.float32)
    b3 = np.zeros(F, np.float32)
    w_out = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, w1, b1, w2, b2, w3, b3, w_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # (B, 16)
            yb = y[idx]

            # forward
            x = emb[xb]  # (B, 16, E)
            x = conv1d_forward(x, w1, b1, 1)
            x = np.maximum(x, 0)
            x = conv1d_forward(x, w2, b2, 2)
            x = np.maximum(x, 0)
            x = conv1d_forward(x, w3, b3, 4)
            x = np.maximum(x, 0)
            x, L = global_avg_pool_forward(x)
            logits = dense_forward(x, w_out, b_out)

            # loss grad
            grad = softmax_cross_entropy_grad(logits, yb)

            # backward
            grad, gw_out, gb_out = dense_backward(x, w_out, b_out, grad)
            grad = global_avg_pool_backward(grad, L)
            grad = grad * (x > 0)  # ReLU after conv3
            grad, gw3, gb3 = conv1d_backward(x, w3, b3, 4, grad)
            grad = grad * (x > 0)  # ReLU after conv2
            grad, gw2, gb2 = conv1d_backward(x, w2, b2, 2, grad)
            grad = grad * (x > 0)  # ReLU after conv1
            grad, gw1, gb1 = conv1d_backward(x, w1, b1, 1, grad)
            # embedding gradient
            gemb = np.zeros_like(emb)
            np.add.at(gemb, xb.ravel(), grad.ravel())

            grads = [gemb, gw1, gb1, gw2, gb2, gw3, gb3, gw_out, gb_out]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr + L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x54434E31, 16, E, F, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tcn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: magic 0x54434E31, d=16, E=16, F=64, C=65; float32 arrays:
 * emb[256*E], w1[F*E*3], b1[F], w2[F*F*3], b2[F], w3[F*F*3], b3[F], w_out[C*F], b_out[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static float *slurp_floats(const char *p, long *n_floats) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n % 4 != 0) { fprintf(stderr, "weights not multiple of 4\n"); exit(3); }
    *n_floats = n / 4;
    float *b = malloc(n);
    if (fread(b, 1, n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static unsigned char *slurp_bytes(const char *p, long *n) {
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static void conv1d(const float *x, int L, int C_in, const float *w, const float *b,
                   int C_out, int dilation, float *out) {
    int pad = (3 - 1) * dilation / 2;
    for (int t = 0; t < L; t++) {
        for (int oc = 0; oc < C_out; oc++) {
            float sum = b[oc];
            for (int k = 0; k < 3; k++) {
                int idx = t + k * dilation - pad;
                if (idx >= 0 && idx < L) {
                    for (int ic = 0; ic < C_in; ic++) {
                        sum += x[idx * C_in + ic] * w[(oc * C_in + ic) * 3 + k];
                    }
                }
            }
            out[t * C_out + oc] = sum > 0 ? sum : 0; // ReLU fused
        }
    }
}

static void global_avg_pool(const float *x, int L, int C, float *out) {
    for (int c = 0; c < C; c++) {
        float sum = 0;
        for (int t = 0; t < L; t++) sum += x[t * C + c];
        out[c] = sum / L;
    }
}

static void dense(const float *x, int in_dim, const float *w, const float *b, int out_dim, float *out) {
    for (int oc = 0; oc < out_dim; oc++) {
        float sum = b[oc];
        for (int ic = 0; ic < in_dim; ic++) sum += x[ic] * w[oc * in_dim + ic];
        out[oc] = sum;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long n_floats; float *weights = slurp_floats(argv[1], &n_floats);
    int32_t *hdr = (int32_t *)weights;
    if (n_floats < 5 || hdr[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], E = hdr[2], F = hdr[3], C = hdr[4];
    if (d != 16 || E != 16 || F != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const float *emb = weights + 5;
    const float *w1 = emb + 256 * E;
    const float *b1 = w1 + F * E * 3;
    const float *w2 = b1 + F;
    const float *b2 = w2 + F * F * 3;
    const float *w3 = b2 + F;
    const float *b3 = w3 + F * F * 3;
    const float *w_out = b3 + F;
    const float *b_out = w_out + C * F;

    long nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *x = N ? slurp_bytes(argv[2], &nx) : NULL;

    float *buf1 = malloc(16 * F * sizeof(float));
    float *buf2 = malloc(16 * F * sizeof(float));
    float *buf3 = malloc(16 * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // embedding lookup
        for (int t = 0; t < 16; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(buf1 + t * E, e, E * sizeof(float));
        }

        // conv1 d=1
        conv1d(buf1, 16, E, w1, b1, F, 1, buf2);
        // conv2 d=2
        conv1d(buf2, 16, F, w2, b2, F, 2, buf3);
        // conv3 d=4
        conv1d(buf3, 16, F, w3, b3, F, 4, buf2); // reuse buf2
        // global avg pool
        global_avg_pool(buf2, 16, F, pool);
        // dense
        dense(pool, F, w_out, b_out, C, logits);

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(buf1); free(buf2); free(buf3); free(pool); free(logits);
    free(weights); free(x);
    return 0;
}
```