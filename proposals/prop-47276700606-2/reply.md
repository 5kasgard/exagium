```hypothesis
Family: label-emb (embedding-based logistic regression/MLP). Replaces one-hot encoding of 8 categorical features (up to 255 values each) with learned 4-dim embeddings, reducing input dimension from ~1000+ to 6 ordinal + 8×4 = 38. A 16-unit ReLU layer captures nonlinear interactions. Expects to match label-linear (0.852) at lower CPU cost (smaller matmuls) or exceed it by learning category similarities. Fails if dev accuracy ≤ 0.850, showing embeddings lose discriminative info vs one-hot.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
E, H = 4, 16  # embedding dim, hidden size (0 = linear)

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
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Column types: 0=ordinal, 1=categorical
    is_cat = np.array([1 if t == "categorical" else 0 for t in types], dtype=np.uint8)
    n_cat = int(is_cat.sum())
    n_ord = d - n_cat
    ord_idx = np.where(is_cat == 0)[0]
    cat_idx = np.where(is_cat == 1)[0]

    # Ordinal normalization
    ord_mu = np.zeros(n_ord, np.float32)
    ord_sd = np.ones(n_ord, np.float32)
    for k, j in enumerate(ord_idx):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        ord_mu[k] = mu
        ord_sd[k] = sd

    # Embeddings: (n_cat, 256, E)
    emb = rng.normal(0, 0.01, (n_cat, 256, E)).astype(np.float32)

    in_dim = n_ord + n_cat * E
    if H:
        W1 = (rng.uniform(-1, 1, (in_dim, H)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (in_dim, C)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [emb, W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(idx)

            # Build features
            z = np.empty((bs, in_dim), np.float32)
            for k, j in enumerate(ord_idx):
                z[:, k] = (xb[:, j].astype(np.float32) - ord_mu[k]) / ord_sd[k]
            for k, j in enumerate(cat_idx):
                z[:, n_ord + k*E : n_ord + (k+1)*E] = emb[k, xb[:, j]]

            # Forward
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = z @ W1 + b1

            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            g_out = (probs / bs).astype(np.float32)

            # Backward
            if H:
                g_W2 = h.T @ g_out + L2 * W2
                g_b2 = g_out.sum(0)
                g_h = g_out @ W2.T
                g_a = g_h * (a > 0)
                g_W1 = z.T @ g_a + L2 * W1
                g_b1 = g_a.sum(0)
                g_z = g_a @ W1.T
                g_emb = np.zeros_like(emb)
                for k, j in enumerate(cat_idx):
                    np.add.at(g_emb[k], xb[:, j], g_z[:, n_ord + k*E : n_ord + (k+1)*E])
                g_emb += L2 * emb
                grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            else:
                g_W1 = z.T @ g_out + L2 * W1
                g_b1 = g_out.sum(0)
                g_z = g_out @ W1.T
                g_emb = np.zeros_like(emb)
                for k, j in enumerate(cat_idx):
                    np.add.at(g_emb[k], xb[:, j], g_z[:, n_ord + k*E : n_ord + (k+1)*E])
                g_emb += L2 * emb
                grads = [g_emb, g_W1, g_b1]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    type_bytes = bytes(is_cat.tolist())
    pad = (4 - (d % 4)) % 4
    header = struct.pack("<5i", 0x454D4231, d, H, C, E) + type_bytes + b'\x00' * pad
    out = header
    out += ord_mu.astype("<f4").tobytes()
    out += ord_sd.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    if H:
        out += params[1].astype("<f4").tobytes()  # W1
        out += params[2].astype("<f4").tobytes()  # b1
        out += params[3].astype("<f4").tobytes()  # W2
        out += params[4].astype("<f4").tobytes()  # b2
    else:
        out += params[1].astype("<f4").tobytes()  # W1
        out += params[2].astype("<f4").tobytes()  # b1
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
    if (hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], E = hd[4];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }

    const unsigned char *types = wb + 20;
    int n_cat = 0, n_ord = 0;
    for (int i = 0; i < d; i++) { if (types[i]) n_cat++; else n_ord++; }
    int in_dim = n_ord + n_cat * E;

    int cat_idx[256], ord_idx[256];
    int ci = 0, oi = 0;
    for (int i = 0; i < d; i++) {
        if (types[i]) cat_idx[ci++] = i;
        else ord_idx[oi++] = i;
    }

    long header_end = 20 + d + ((4 - (d % 4)) % 4);
    const float *ptr = (const float *)(wb + header_end);
    const float *ord_mu = ptr; ptr += n_ord;
    const float *ord_sd = ptr; ptr += n_ord;
    const float *emb = ptr; ptr += (long)n_cat * 256 * E;
    const float *W1 = ptr; ptr += (long)in_dim * (H ? H : C);
    const float *b1 = ptr; ptr += (H ? H : C);
    const float *W2 = NULL, *b2 = NULL;
    if (H) { W2 = ptr; ptr += (long)H * C; b2 = ptr; }

    long expected = (long)(ptr + (H ? C : 0) - (const float *)wb) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * in_dim);
    float *h = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int o = 0; o < n_ord; o++) {
            int val = xi[ord_idx[o]];
            z[o] = (val - ord_mu[o]) / ord_sd[o];
        }
        for (int c = 0; c < n_cat; c++) {
            int val = xi[cat_idx[c]];
            const float *e = emb + ((long)c * 256 + val) * E;
            for (int e = 0; e < E; e++) z[n_ord + c * E + e] = e[e];
        }

        if (H) {
            for (int u = 0; u < H; u++) {
                float sum = b1[u];
                for (int j = 0; j < in_dim; j++) sum += z[j] * W1[(long)j * H + u];
                h[u] = sum > 0 ? sum : 0;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < in_dim; j++) sum += z[j] * W1[(long)j * C + c];
                logits[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```