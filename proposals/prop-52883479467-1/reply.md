```hypothesis
Family: label-deriv — logistic regression on [original, 1st diff, 2nd diff] for ordinal bytes.
Why: Anomalies in sinusoids (spikes, level shifts, freq changes) produce strong, localized signals in temporal derivatives; a linear model on this expanded feature set captures them with minimal compute.
Failure: Dev accuracy ≤ label-linear (derivatives add no discriminative power for this task).
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand_features(X, types):
    n, d = X.shape
    specs = []
    feats = []
    for j, t in enumerate(types):
        if t == "ordinal":
            feats.append(X[:, j].astype(np.float32))
            specs.append((0, j, 0))
            diff1 = np.zeros(n, np.float32)
            diff1[1:] = X[1:, j].astype(np.float32) - X[:-1, j].astype(np.float32)
            feats.append(diff1)
            specs.append((1, j, 0))
            diff2 = np.zeros(n, np.float32)
            diff2[2:] = (X[2:, j].astype(np.float32) - 2*X[1:-1, j].astype(np.float32) + X[:-2, j].astype(np.float32))
            feats.append(diff2)
            specs.append((2, j, 0))
        else:
            vals = np.unique(X[:, j])
            for v in vals:
                feats.append((X[:, j] == v).astype(np.float32))
                specs.append((3, j, v))
    Z = np.column_stack(feats).astype(np.float32)
    return Z, specs

def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    Z, specs = expand_features(X_bytes, types)
    k = Z.shape[1]

    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    def softmax_grad(logits, y_idx):
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    spec_bytes = bytearray()
    for tp, p1, p2 in specs:
        spec_bytes += struct.pack("<3B", tp, p1, p2)

    magic = 0x44455231
    header = struct.pack("<5I", magic, d, C, k, len(specs))
    out = header + spec_bytes + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x44455231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3], num_specs = hd[4];

    unsigned char *spec_ptr = wb + 20;
    if (nw < 20 + (long)num_specs * 3) { fprintf(stderr, "bad weights: specs\n"); return 3; }

    float *mu = (float *)(spec_ptr + num_specs * 3);
    float *sd = mu + k;
    float *W = sd + k;
    float *b = W + (long)k * C;

    long expected = 20 + (long)num_specs * 3 + 4L * (k + k + (long)k * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(k * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        int feat_idx = 0;
        unsigned char *spec_iter = spec_ptr;
        for (int s = 0; s < num_specs; s++) {
            uint8_t type = spec_iter[0];
            uint8_t p1 = spec_iter[1];
            uint8_t p2 = spec_iter[2];
            spec_iter += 3;

            float val = 0.0f;
            if (type == 0) {
                val = xi[p1];
            } else if (type == 1) {
                val = (p1 == 0) ? 0.0f : (float)xi[p1] - (float)xi[p1 - 1];
            } else if (type == 2) {
                val = (p1 < 2) ? 0.0f : (float)xi[p1] - 2.0f * (float)xi[p1 - 1] + (float)xi[p1 - 2];
            } else if (type == 3) {
                val = (xi[p1] == p2) ? 1.0f : 0.0f;
            }
            features[feat_idx] = (val - mu[feat_idx]) / sd[feat_idx];
            feat_idx++;
        }

        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int f = 0; f < k; f++) {
            float fv = features[f];
            if (fv == 0.0f) continue;
            const float *Wf = W + (long)f * C;
            for (int c = 0; c < C; c++) logits[c] += fv * Wf[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```