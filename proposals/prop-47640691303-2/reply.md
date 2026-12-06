```hypothesis
Factorization Machine (label-fm) with 8-dimensional pairwise interactions. Captures feature crosses (e.g., education×occupation, marital-status×sex) critical for Adult income prediction, while maintaining O(d·factor_dim) inference via precomputed per-byte lookup tables. Trained with Adam (lr=3e-3, L2=1e-4) on the full expanded feature space (ordinal z-scored, categorical one-hot). Expected dev accuracy >0.855 at ~1000 Ir/item. Failure: dev ≤0.8524 or Ir/item >2000.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
FACTOR_DIM = 8
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 14
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Build encoders and expanded feature mapping
    encoders = []
    k = 0
    for j, t in enumerate(card["input"]["types"]):
        if t == "ordinal":
            col = X[:, j].astype(np.float64)
            mu = col.mean()
            sd = col.std()
            if sd == 0: sd = 1.0
            encoders.append({"type": "ordinal", "mu": mu, "sd": sd, "feat_idx": k})
            k += 1
        else:
            vals = np.unique(X[:, j])
            mapping = {int(v): k + i for i, v in enumerate(vals)}
            encoders.append({"type": "categorical", "mapping": mapping, "start": k, "num": len(vals)})
            k += len(vals)

    # Build dense design matrix Z (n x k)
    Z = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        enc = encoders[j]
        if enc["type"] == "ordinal":
            idx = enc["feat_idx"]
            Z[:, idx] = (X[:, j].astype(np.float32) - enc["mu"]) / enc["sd"]
        else:
            for val, idx in enc["mapping"].items():
                mask = (X[:, j] == val)
                Z[mask, idx] = 1.0

    # Initialize FM parameters
    scale = 1.0 / math.sqrt(k)
    w = rng.uniform(-scale, scale, k).astype(np.float32)
    V = rng.uniform(-scale, scale, (k, FACTOR_DIM)).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    m_b = np.float32(0.0); v_b = np.float32(0.0)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    indices = np.arange(n)

    for epoch in range(epochs):
        rng.shuffle(indices)
        for s in range(0, n, BATCH):
            idx = indices[s:s+BATCH]
            z = Z[idx]
            yy = y[idx]
            B = len(idx)

            # Forward pass
            linear = z @ w
            sum_V_f = np.zeros((B, FACTOR_DIM), dtype=np.float32)
            inter = np.zeros(B, dtype=np.float32)
            for f in range(FACTOR_DIM):
                Vf = V[:, f]
                sv = z @ Vf
                sum_V_f[:, f] = sv
                sv2 = (z * z) @ (Vf * Vf)
                inter += 0.5 * (sv * sv - sv2)
            score = bias + linear + inter

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-score))
            g = (p - yy).astype(np.float32)

            # Gradients
            dbias = g.mean()
            dw = (z.T @ g) / B + L2 * w

            dV = np.zeros_like(V)
            z2 = z * z
            for f in range(FACTOR_DIM):
                Vf = V[:, f]
                sv = sum_V_f[:, f]
                term1 = z.T @ (g * sv)
                term2 = Vf * (z2.T @ g)
                dV[:, f] = (term1 - term2) / B + L2 * Vf

            # Adam updates
            t += 1
            # bias
            m_b = beta1 * m_b + (1 - beta1) * dbias
            v_b = beta2 * v_b + (1 - beta2) * (dbias * dbias)
            bias -= LR * (m_b / (1 - beta1**t)) / (np.sqrt(v_b / (1 - beta2**t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * dw
            v_w = beta2 * v_w + (1 - beta2) * (dw * dw)
            w -= LR * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * dV
            v_V = beta2 * v_V + (1 - beta2) * (dV * dV)
            V -= LR * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)

    # Build per-byte lookup tables
    L_table = np.zeros((d, 256), dtype=np.float32)
    V_table = np.zeros((d, 256, FACTOR_DIM), dtype=np.float32)
    for j in range(d):
        enc = encoders[j]
        if enc["type"] == "ordinal":
            idx = enc["feat_idx"]
            mu, sd = enc["mu"], enc["sd"]
            for v in range(256):
                x = (v - mu) / sd
                L_table[j, v] = w[idx] * x
                V_table[j, v, :] = V[idx, :] * x
        else:
            mapping = enc["mapping"]
            for v in range(256):
                if v in mapping:
                    idx = mapping[v]
                    L_table[j, v] = w[idx]
                    V_table[j, v, :] = V[idx, :]
                else:
                    L_table[j, v] = 0.0
                    V_table[j, v, :] = 0.0

    # Write weights.bin: magic, d, factor_dim, C, bias, L_table, V_table
    magic = 0x464D31  # 'FM1'
    header = struct.pack("<4i", magic, d, FACTOR_DIM, C)
    bias_bytes = struct.pack("<f", bias)
    L_bytes = L_table.astype("<f4").tobytes()
    V_bytes = V_table.astype("<f4").tobytes()
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(bias_bytes)
        f.write(L_bytes)
        f.write(V_bytes)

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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], factor_dim = hd[2], C = hd[3];
    if (d != 14 || C != 2 || factor_dim <= 0 || factor_dim > 64) { fprintf(stderr, "bad weights params\n"); return 3; }

    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * factor_dim;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(wb + 16);
    const float *L_table = (const float *)(wb + 20);
    const float *V_table = (const float *)(wb + 20 + 4L * d * 256);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float sum_L = bias[0];
        float sum_V[64], sum_V2[64];
        for (int f = 0; f < factor_dim; f++) { sum_V[f] = 0.0f; sum_V2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            int idx = j * 256 + v;
            sum_L += L_table[idx];
            const float *V_row = V_table + (long)idx * factor_dim;
            for (int f = 0; f < factor_dim; f++) {
                float val = V_row[f];
                sum_V[f] += val;
                sum_V2[f] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < factor_dim; f++)
            interaction += 0.5f * (sum_V[f] * sum_V[f] - sum_V2[f]);
        float score = sum_L + interaction;

        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```