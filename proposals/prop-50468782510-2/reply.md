```hypothesis
Family: label-conv1d (tiny 1D CNN). The anomaly windows are 64-step quantized sinusoids; anomalies (spike, level shift, frequency change) manifest as local temporal disruptions that 1D convolutions capture efficiently. A 2-layer CNN (4 ch × kernel 7, 4 ch × kernel 5) with global average pooling and a 2-class head has ~126 parameters—fast enough to beat label-linear on accuracy while staying well under CPU budget. Failure mode: if the sinusoid phase varies wildly per window, translation-equivariant filters may not align; dev accuracy ≤ label-linear would show this.
```
```python
"""label-conv1d: tiny 1D CNN for 64-byte ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture (fixed): input 64×1 → Conv1D(4, k=7, pad=3) → ReLU → Conv1D(4, k=5, pad=2) → ReLU
→ GlobalAvgPool → Linear(4→2). Exports flat float32 weights: magic, W1[4,7], b1[4], W2[4,4,5], b2[4], W3[4,2], b3[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434F4E56  # 'CONV'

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
    assert d == 64
    C = card["classes"]
    assert C == 2

    # Dequantize: byte 0..255 -> (x+4)/8*255 ≈ byte, so x = byte/255*8 - 4
    Xf = (X.astype(np.float32) * (8.0/255.0) - 4.0)[:, :, None]  # (n, 64, 1)

    rng = np.random.default_rng(SEED)
    # He init
    W1 = rng.normal(0, math.sqrt(2.0/7), (4, 7)).astype(np.float32)   # (4,7)
    b1 = np.zeros(4, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/(4*5)), (4, 4, 5)).astype(np.float32)  # (4,4,5)
    b2 = np.zeros(4, np.float32)
    W3 = rng.normal(0, math.sqrt(2.0/4), (4, 2)).astype(np.float32)   # (4,2)
    b3 = np.zeros(2, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xf[idx]          # (b, 64, 1)
            yy = y[idx]          # (b,)
            bsz = x.shape[0]

            # ---- Forward ----
            # Conv1: pad 3
            x_pad = np.pad(x, ((0,0),(3,3),(0,0)), mode='constant')  # (b, 70, 1)
            h1_pre = np.zeros((bsz, 64, 4), np.float32)
            for oc in range(4):
                for ki in range(7):
                    h1_pre[:, :, oc] += x_pad[:, ki:ki+64, 0] * W1[oc, ki]
                h1_pre[:, :, oc] += b1[oc]
            h1 = np.maximum(h1_pre, 0)

            # Conv2: pad 2
            h1_pad = np.pad(h1, ((0,0),(2,2),(0,0)), mode='constant')  # (b, 68, 4)
            h2_pre = np.zeros((bsz, 64, 4), np.float32)
            for oc in range(4):
                for ic in range(4):
                    for ki in range(5):
                        h2_pre[:, :, oc] += h1_pad[:, ki:ki+64, ic] * W2[oc, ic, ki]
                h2_pre[:, :, oc] += b2[oc]
            h2 = np.maximum(h2_pre, 0)

            # GlobalAvgPool
            gap = h2.mean(axis=1)  # (b, 4)

            # FC
            logits = gap @ W3 + b3  # (b, 2)

            # Softmax + CE grad
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            dlogits = (probs / bsz).astype(np.float32)  # (b, 2)

            # ---- Backward ----
            # FC
            dW3 = gap.T @ dlogits          # (4,2)
            db3 = dlogits.sum(axis=0)      # (2,)
            dgap = dlogits @ W3.T          # (b,4)

            # GAP
            dh2 = dgap[:, None, :] / 64.0  # (b,1,4)
            dh2_pre = dh2 * (h2_pre > 0)   # (b,64,4)

            # Conv2
            dW2 = np.zeros_like(W2)
            db2 = np.zeros_like(b2)
            dh1_pad = np.zeros_like(h1_pad)
            for oc in range(4):
                for ic in range(4):
                    for ki in range(5):
                        dW2[oc, ic, ki] = np.sum(h1_pad[:, ki:ki+64, ic] * dh2_pre[:, :, oc])
                        dh1_pad[:, ki:ki+64, ic] += dh2_pre[:, :, oc] * W2[oc, ic, ki]
                db2[oc] = np.sum(dh2_pre[:, :, oc])
            dh1 = dh1_pad[:, 2:66, :]      # (b,64,4)
            dh1_pre = dh1 * (h1_pre > 0)

            # Conv1
            dW1 = np.zeros_like(W1)
            db1 = np.zeros_like(b1)
            for oc in range(4):
                for ki in range(7):
                    dW1[oc, ki] = np.sum(x_pad[:, ki:ki+64, 0] * dh1_pre[:, :, oc])
                db1[oc] = np.sum(dh1_pre[:, :, oc])

            grads = [dW1, db1, dW2, db2, dW3, db3]

            # L2
            for i, p in enumerate(params):
                grads[i] += L2 * p

            # Adam
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    flat = np.concatenate([
        W1.ravel(), b1.ravel(),
        W2.ravel(), b2.ravel(),
        W3.ravel(), b3.ravel()
    ]).astype('<f4')
    out = struct.pack("<2i", MAGIC, 1) + flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (quantized sinusoid). Output: 1-byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 8 || hd[0] != 0x434F4E56 || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    /* expected: 2 int32 header + 126 float32 = 8 + 504 = 512 bytes */
    if (nw != 512) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 2);
    const float *W1 = p; p += 4*7;       /* 28 */
    const float *b1 = p; p += 4;         /* 4 */
    const float *W2 = p; p += 4*4*5;     /* 80 */
    const float *b2 = p; p += 4;         /* 4 */
    const float *W3 = p; p += 4*2;       /* 8 */
    const float *b3 = p;                 /* 2 */

    /* dequantization table: byte -> (byte/255)*8 - 4 */
    float dequant[256];
    for (int i = 0; i < 256; i++) dequant[i] = i * (8.0f/255.0f) - 4.0f;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float h1[64][4], h2[64][4], gap[4], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Conv1: 4 filters, kernel 7, pad 3 */
        for (int oc = 0; oc < 4; oc++) {
            for (int t = 0; t < 64; t++) {
                float sum = b1[oc];
                for (int ki = 0; ki < 7; ki++) {
                    int idx = t + ki - 3;
                    if (idx >= 0 && idx < 64) sum += dequant[xi[idx]] * W1[oc*7 + ki];
                }
                h1[t][oc] = sum > 0.0f ? sum : 0.0f;  /* ReLU */
            }
        }

        /* Conv2: 4 in, 4 out, kernel 5, pad 2 */
        for (int oc = 0; oc < 4; oc++) {
            for (int t = 0; t < 64; t++) {
                float sum = b2[oc];
                for (int ic = 0; ic < 4; ic++) {
                    for (int ki = 0; ki < 5; ki++) {
                        int idx = t + ki - 2;
                        if (idx >= 0 && idx < 64) sum += h1[idx][ic] * W2[(oc*4 + ic)*5 + ki];
                    }
                }
                h2[t][oc] = sum > 0.0f ? sum : 0.0f;  /* ReLU */
            }
        }

        /* GlobalAvgPool */
        for (int oc = 0; oc < 4; oc++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) sum += h2[t][oc];
            gap[oc] = sum / 64.0f;
        }

        /* FC: 4 -> 2 */
        for (int c = 0; c < 2; c++) {
            float sum = b3[c];
            for (int oc = 0; oc < 4; oc++) sum += gap[oc] * W3[oc*2 + c];
            logits[c] = sum;
        }

        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```