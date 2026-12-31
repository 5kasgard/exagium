```hypothesis
Family: label-diff (difference-augmented linear model). Adds quantized first/second differences per time step to capture spike, level-shift, and frequency-change signatures that raw bytes miss. Uses per-position, per-feature-type lookup tables (raw:256, diff1:32, diff2:16 bins) with shared logistic-regression training. Should beat label-linear (0.9695) and reach ~0.98+ at ~3x inference cost. Fails if dev accuracy < 0.97 or instructions/item > 20000.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
BINS_RAW, BINS_D1, BINS_D2 = 256, 32, 16
MAGIC = 0x44494646  # 'DIFF'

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
    d = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Features: raw byte, diff1 (x[j]-x[j-1], 0 at j=0), diff2 (x[j]-2x[j-1]+x[j-2], 0 at j=0,1)
    feat_raw = X.astype(np.int32)
    diff1 = np.zeros((n, d), np.int32)
    diff1[:, 1:] = X[:, 1:].astype(np.int32) - X[:, :-1].astype(np.int32)
    diff2 = np.zeros((n, d), np.int32)
    diff2[:, 2:] = (X[:, 2:].astype(np.int32)
                    - 2 * X[:, 1:-1].astype(np.int32)
                    + X[:, :-2].astype(np.int32))

    # Quantize to bins
    bin_raw = feat_raw
    bin_d1 = ((diff1 + 255) * BINS_D1 >> 9).clip(0, BINS_D1 - 1).astype(np.int32)
    bin_d2 = ((diff2 + 510) * BINS_D2 >> 10).clip(0, BINS_D2 - 1).astype(np.int32)

    # Weight tables: [d, bins, C]
    W_raw = rng.uniform(-1, 1, (d, BINS_RAW, C)).astype(np.float32) * math.sqrt(6.0 / BINS_RAW)
    W_d1  = rng.uniform(-1, 1, (d, BINS_D1,  C)).astype(np.float32) * math.sqrt(6.0 / BINS_D1)
    W_d2  = rng.uniform(-1, 1, (d, BINS_D2,  C)).astype(np.float32) * math.sqrt(6.0 / BINS_D2)
    bias = np.zeros(C, np.float32)

    params = [W_raw, W_d1, W_d2, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            bs = len(idx)
            logits = np.zeros((bs, C), np.float32)

            for j in range(d):
                logits += W_raw[j, bin_raw[idx, j]]
                logits += W_d1[j,  bin_d1[idx, j]]
                logits += W_d2[j,  bin_d2[idx, j]]
            logits += bias

            # Softmax gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), y[idx]] -= 1.0
            grad_logits = probs / bs

            grad_W_raw = np.zeros_like(W_raw)
            grad_W_d1  = np.zeros_like(W_d1)
            grad_W_d2  = np.zeros_like(W_d2)
            grad_bias  = grad_logits.sum(axis=0)

            for j in range(d):
                np.add.at(grad_W_raw[j], bin_raw[idx, j], grad_logits)
                np.add.at(grad_W_d1[j],  bin_d1[idx, j],  grad_logits)
                np.add.at(grad_W_d2[j],  bin_d2[idx, j],  grad_logits)

            grad_W_raw += L2 * W_raw
            grad_W_d1  += L2 * W_d1
            grad_W_d2  += L2 * W_d2

            t += 1
            grads = [grad_W_raw, grad_W_d1, grad_W_d2, grad_bias]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: magic, d, n_feat=3, C, bins[3], then tables, then bias
    header = struct.pack("<7i", MAGIC, d, 3, C, BINS_RAW, BINS_D1, BINS_D2)
    out = header
    out += W_raw.astype("<f4").tobytes()
    out += W_d1.astype("<f4").tobytes()
    out += W_d2.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);

    if (nw < 28 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_feat = hd[2], C = hd[3];
    int bins[3] = {hd[4], hd[5], hd[6]};
    if (d != 64 || n_feat != 3 || C != 2 || bins[0] != 256 || bins[1] != 32 || bins[2] != 16) {
        fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 28L + 4L * ((long)d * bins[0] * C + (long)d * bins[1] * C + (long)d * bins[2] * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_raw = (const float *)(hd + 7);
    const float *W_d1  = W_raw + (long)d * bins[0] * C;
    const float *W_d2  = W_d1  + (long)d * bins[1] * C;
    const float *bias  = W_d2  + (long)d * bins[2] * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        logits[0] = bias[0]; logits[1] = bias[1];

        // j = 0
        int raw = xi[0];
        const float *w = W_raw + 0 * bins[0] * C + raw * C;
        logits[0] += w[0]; logits[1] += w[1];
        int bin1 = (0 + 255) * 32 >> 9;  // diff1=0
        int bin2 = (0 + 510) * 16 >> 10; // diff2=0
        w = W_d1 + 0 * bins[1] * C + bin1 * C;
        logits[0] += w[0]; logits[1] += w[1];
        w = W_d2 + 0 * bins[2] * C + bin2 * C;
        logits[0] += w[0]; logits[1] += w[1];

        // j = 1
        raw = xi[1];
        w = W_raw + 1 * bins[0] * C + raw * C;
        logits[0] += w[0]; logits[1] += w[1];
        int diff1 = (int)xi[1] - (int)xi[0];
        bin1 = (diff1 + 255) * 32 >> 9;
        w = W_d1 + 1 * bins[1] * C + bin1 * C;
        logits[0] += w[0]; logits[1] += w[1];
        bin2 = (0 + 510) * 16 >> 10; // diff2=0
        w = W_d2 + 1 * bins[2] * C + bin2 * C;
        logits[0] += w[0]; logits[1] += w[1];

        // j = 2..63
        for (int j = 2; j < d; j++) {
            raw = xi[j];
            w = W_raw + (long)j * bins[0] * C + raw * C;
            logits[0] += w[0]; logits[1] += w[1];

            diff1 = (int)xi[j] - (int)xi[j-1];
            bin1 = (diff1 + 255) * 32 >> 9;
            w = W_d1 + (long)j * bins[1] * C + bin1 * C;
            logits[0] += w[0]; logits[1] += w[1];

            int diff2 = (int)xi[j] - 2*(int)xi[j-1] + (int)xi[j-2];
            bin2 = (diff2 + 510) * 16 >> 10;
            w = W_d2 + (long)j * bins[2] * C + bin2 * C;
            logits[0] += w[0]; logits[1] += w[1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```