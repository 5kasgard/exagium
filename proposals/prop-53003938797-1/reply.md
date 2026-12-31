```hypothesis
Family: anomlp (1D CNN with global average pooling for anomaly detection).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN can capture with few parameters. The linear baseline ignores temporal structure; a convolutional layer with ReLU and global pooling exploits it efficiently.
Failure: If dev accuracy is below 0.97 (linear's 0.9695) or inference cost exceeds 20k instructions/item.
```

```python
"""anomlp: 1D CNN (8 filters, kernel 5) + global avg pool + dense for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic(ANOM), nf, ks, ic, nc, mean, std,
conv_w[nf,ks], conv_b[nf], dense_w[nf,nc], dense_b[nc] (all float32 little-endian)."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 100
NF = 8          # number of filters
KS = 5          # kernel size
PAD = (KS - 1) // 2  # same padding
NC = 2          # classes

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
    n, d = X.shape
    assert d == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)

    # Global normalization
    mean = X.mean().astype(np.float32)
    std = X.std().astype(np.float32)
    if std == 0:
        std = 1.0
    Xn = (X.astype(np.float32) - mean) / std  # (n, 64)

    # Initialize weights (He init for ReLU)
    conv_w = rng.normal(0, math.sqrt(2.0 / KS), size=(NF, KS)).astype(np.float32)
    conv_b = np.zeros(NF, np.float32)
    dense_w = rng.normal(0, math.sqrt(2.0 / NF), size=(NF, NC)).astype(np.float32)
    dense_b = np.zeros(NC, np.float32)

    # Adam state
    params = [conv_w, conv_b, dense_w, dense_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(xb):
        # xb: (B, 64)
        B = xb.shape[0]
        # pad
        xp = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')  # (B, 64+2*PAD)
        # conv
        conv_out = np.zeros((B, 64, NF), np.float32)
        for f in range(NF):
            for i in range(64):
                conv_out[:, i, f] = (xp[:, i:i+KS] * conv_w[f]).sum(axis=1) + conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global average pool
        gap = conv_out.mean(axis=1)  # (B, NF)
        # dense
        logits = gap @ dense_w + dense_b  # (B, NC)
        return logits, conv_out, gap

    def loss_grad(logits, yb):
        # logits (B, NC), yb (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # (B, NC)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, conv_out, gap = forward(xb)
            grad_logits = loss_grad(logits, yb)  # (B, NC)

            # dense gradients
            grad_dense_w = gap.T @ grad_logits  # (NF, NC)
            grad_dense_b = grad_logits.sum(axis=0)  # (NC,)

            # gap gradients
            grad_gap = grad_logits @ dense_w.T  # (B, NF)

            # ReLU gradients
            grad_conv_out = grad_gap[:, None, :] / 64.0  # (B, 1, NF) -> broadcast to (B, 64, NF)
            grad_conv_out = grad_conv_out * (conv_out > 0)

            # conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            xp = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            for f in range(NF):
                for i in range(64):
                    # xp[:, i:i+KS] shape (B, KS)
                    # grad_conv_out[:, i, f] shape (B,)
                    grad_conv_w[f] += (xp[:, i:i+KS].T @ grad_conv_out[:, i, f]).astype(np.float32)
                grad_conv_b[f] = grad_conv_out[:, :, f].sum()

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    magic = 0x414E4F4D  # 'ANOM'
    header = struct.pack("<5i2f", magic, NF, KS, 1, NC, mean, std)
    body = (conv_w.tobytes() + conv_b.tobytes() +
            dense_w.tobytes() + dense_b.tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* anomlp inference: ./infer weights.bin in.rec N
 * 1D CNN (8 filters, kernel 5, same padding) + global avg pool + dense (2 classes).
 * Input record: 64 bytes. Output: one byte class index per record. */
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
    if (nw < 4 + 5*4 + 2*4) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int NF = (int)hdr[1];
    int KS = (int)hdr[2];
    int IC = (int)hdr[3];
    int NC = (int)hdr[4];
    if (IC != 1 || NC != 2 || NF != 8 || KS != 5) { fprintf(stderr, "unexpected arch\n"); return 3; }

    float *fp = (float *)(hdr + 5);
    float mean = fp[0];
    float std = fp[1];
    fp += 2;

    float *conv_w = fp; fp += NF * KS;
    float *conv_b = fp; fp += NF;
    float *dense_w = fp; fp += NF * NC;
    float *dense_b = fp; fp += NC;

    long expected = 4 + 5*4 + 2*4 + (NF*KS + NF + NF*NC + NC)*4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const int PAD = (KS - 1) / 2;
    const int D = 64;
    const int DP = D + 2*PAD;

    float *padded = malloc(DP * sizeof(float));
    float *conv_out = malloc(D * NF * sizeof(float));
    float *gap = malloc(NF * sizeof(float));
    float *logits = malloc(NC * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // normalize and pad
        for (int p = 0; p < PAD; p++) padded[p] = 0.0f;
        for (int j = 0; j < D; j++) padded[PAD + j] = (xi[j] - mean) / std;
        for (int p = 0; p < PAD; p++) padded[PAD + D + p] = 0.0f;

        // conv + ReLU
        for (int f = 0; f < NF; f++) {
            const float *w = conv_w + f * KS;
            float b = conv_b[f];
            for (int t = 0; t < D; t++) {
                float sum = b;
                for (int kk = 0; kk < KS; kk++) sum += padded[t + kk] * w[kk];
                conv_out[t * NF + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pool
        for (int f = 0; f < NF; f++) {
            float s = 0;
            for (int t = 0; t < D; t++) s += conv_out[t * NF + f];
            gap[f] = s / D;
        }

        // dense
        for (int c = 0; c < NC; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < NF; f++) sum += gap[f] * dense_w[f * NC + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < NC; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(padded); free(conv_out); free(gap); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```