```hypothesis
Family: label-tconv (tiny 1D temporal convolution + global max pooling + linear head).
Why: Anomalies are local temporal patterns (spikes ±8σ, level shifts +6σ, frequency changes) in 64-sample quantized sinusoids. A linear per-position model (label-linear) cannot share statistical strength across time; a small 1D conv with kernel=3 learns shared edge/spike detectors, ReLU+abs captures both polarities, global max pooling gives translation invariance, and a 2-class linear head decides. With K=8 filters this is ~50 params vs ~32k for label-linear, so inference is ~20× fewer FLOPs. If dev accuracy does not exceed label-linear, the inductive bias (local + translation invariant) is mismatched to the anomaly types.
```
```python
"""label-tconv: tiny 1D temporal convolution for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: global z-score -> K filters (kernel=3) -> ReLU+abs -> global max pool -> linear (2 classes).
Exported weights.bin: magic 0x54434E31, d, K, C; float32 mean, std; float32 W[K][3], b[K]; float32 W2[K][C], b2[C]."""
import json, math, struct, sys

import numpy as np

K = 8           # number of filters
KERNEL = 3      # filter width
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
    assert d == 64 and KERNEL <= d
    rng = np.random.default_rng(SEED)

    # Global normalization over all training bytes
    Xf = X.astype(np.float32).ravel()
    mean = float(Xf.mean())
    std = float(Xf.std() or 1.0)
    Xn = ((X.astype(np.float32) - mean) / std)  # (n, d)

    # Parameters: W[K, KERNEL], b[K], W2[K, C], b2[C]
    scale = math.sqrt(6.0 / KERNEL)
    W = (rng.uniform(-1, 1, (K, KERNEL)) * scale).astype(np.float32)
    b = np.zeros(K, np.float32)
    W2 = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps_per_epoch = max(1, (n + BATCH - 1) // BATCH)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # (B, d)
            yb = y[idx]           # (B,)
            B = xb.shape[0]

            # Convolution: valid, stride 1 -> (B, K, L) where L = d - KERNEL + 1
            L = d - KERNEL + 1
            conv = np.zeros((B, K, L), np.float32)
            for k in range(K):
                for p in range(KERNEL):
                    conv[:, k, :] += xb[:, p:p+L] * W[k, p]
                conv[:, k, :] += b[k]

            # ReLU + abs (so both polarities pass)
            act = np.abs(np.maximum(conv, 0.0))  # (B, K, L)

            # Global max pool over L -> (B, K)
            pooled = act.max(axis=2)

            # Linear head
            logits = pooled @ W2 + b2  # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # (B, C)

            # Backprop to pooled
            grad_pooled = grad_logits @ W2.T  # (B, K)

            # Backprop through max pool + abs + ReLU
            # For each (b, k), find argmax over L; gradient flows only there if activation > 0
            grad_conv = np.zeros_like(conv)
            for bi in range(B):
                for ki in range(K):
                    lmax = int(np.argmax(act[bi, ki]))
                    if conv[bi, ki, lmax] > 0:  # ReLU was active
                        grad_conv[bi, ki, lmax] = grad_pooled[bi, ki]

            # Gradients for W, b
            grad_W = np.zeros_like(W)
            grad_b = np.zeros_like(b)
            for k in range(K):
                for p in range(KERNEL):
                    grad_W[k, p] = np.sum(grad_conv[:, k, :] * xb[:, p:p+L]) + L2 * W[k, p]
                grad_b[k] = np.sum(grad_conv[:, k, :]) + L2 * b[k]

            # Gradients for W2, b2
            grad_W2 = pooled.T @ grad_logits + L2 * W2  # (K, C)
            grad_b2 = grad_logits.sum(axis=0) + L2 * b2

            grads = [grad_W, grad_b, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights.bin
    # magic, d, K, C
    header = struct.pack("<4i", 0x54434E31, d, K, C)
    body = bytearray()
    body += struct.pack("<ff", mean, std)
    body += W.astype("<f4").tobytes()
    body += b.astype("<f4").tobytes()
    body += W2.astype("<f4").tobytes()
    body += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-tconv inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weights format: magic 0x54434E31, int32 d, K, C; float32 mean, std; float32 W[K][3], b[K], W2[K][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K <= 0 || K > 64 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int KERNEL = 3;
    int L = d - KERNEL + 1;  // 62
    long expected = 16L + 2*4L + (long)K*KERNEL*4L + (long)K*4L + (long)K*C*4L + (long)C*4L;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    float mean = ptr[0], std = ptr[1]; ptr += 2;
    const float *W = ptr; ptr += (long)K * KERNEL;
    const float *b = ptr; ptr += K;
    const float *W2 = ptr; ptr += (long)K * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *pooled = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean) / std;

        // Convolution + ReLU + abs + max pool
        for (int kk = 0; kk < K; kk++) {
            float maxv = 0.0f;
            for (int l = 0; l < L; l++) {
                float acc = b[kk];
                for (int p = 0; p < KERNEL; p++) acc += norm[l + p] * W[(long)kk * KERNEL + p];
                float act = acc > 0.0f ? acc : 0.0f;  // ReLU
                if (act < 0) act = -act;              // abs (redundant but explicit)
                if (act > maxv) maxv = act;
            }
            pooled[kk] = maxv;
        }

        // Linear head
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int kk = 0; kk < K; kk++) acc += pooled[kk] * W2[(long)kk * C + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```