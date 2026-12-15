```hypothesis
Family: label-cnn (character-level CNN with shared embeddings, multi-width convolutions, global max pooling)
Why: CNNs efficiently capture local n-gram patterns of varying lengths (2-5) crucial for character-level prediction. Shared embeddings reduce parameters and generalize across positions. Global max pooling makes the model invariant to exact pattern positions within the 16-byte window. This should outperform Kneser-Ney by learning distributed representations and non-linear n-gram combinations.
Failure: If dev accuracy ≤ 0.5157 (label-kn) or inference cost (Ir/item) exceeds label-gbdt (131k) significantly.
```

```python
"""label-cnn: character-level CNN with shared embeddings, multi-width convolutions, global max pooling.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embedding(256,16) -> Conv1D widths [2,3,4,5] x32 filters -> ReLU -> global max pool -> Linear(128,65).
Exported binary: magic 0x434E4E31, emb_dim, n_fs, n_filters, filter_sizes[4], n_classes,
embedding[256*emb_dim], for each fs: conv_w[n_filters*fs*emb_dim], conv_b[n_filters], fc_w[128*65], fc_b[65] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

EMB_DIM = 16
FILTER_SIZES = [2, 3, 4, 5]
N_FILTERS = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(rng, n_classes):
    params = {}
    # embedding
    params["E"] = (rng.uniform(-1, 1, (256, EMB_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # conv layers
    for fs in FILTER_SIZES:
        fan_in = fs * EMB_DIM
        params[f"W{fs}"] = (rng.uniform(-1, 1, (N_FILTERS, fs, EMB_DIM)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        params[f"b{fs}"] = np.zeros(N_FILTERS, np.float32)
    # fc
    total_filters = N_FILTERS * len(FILTER_SIZES)
    params["Wfc"] = (rng.uniform(-1, 1, (total_filters, n_classes)) * math.sqrt(6.0 / total_filters)).astype(np.float32)
    params["bfc"] = np.zeros(n_classes, np.float32)
    return params


def forward(params, X, train=False):
    """X: (N,16) uint8. Returns logits (N,C) and cache for backward."""
    N = X.shape[0]
    # embedding lookup
    emb = params["E"][X]  # (N,16,EMB_DIM)
    cache = {"emb": emb, "X": X}
    pooled = []
    for fs in FILTER_SIZES:
        W = params[f"W{fs}"]  # (F, fs, EMB_DIM)
        b = params[f"b{fs}"]  # (F,)
        # conv: (N, 16-fs+1, F)
        conv_out = np.zeros((N, 16 - fs + 1, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            # vectorized over batch and positions
            for p in range(16 - fs + 1):
                conv_out[:, p, f] = np.sum(emb[:, p:p+fs] * W[f], axis=(1,2))
        conv_out += b
        relu = np.maximum(conv_out, 0)
        # global max pool
        max_vals = np.max(relu, axis=1)  # (N, F)
        max_idx = np.argmax(relu, axis=1)  # (N, F)
        pooled.append(max_vals)
        if train:
            cache[f"relu_{fs}"] = relu
            cache[f"max_idx_{fs}"] = max_idx
    concat = np.concatenate(pooled, axis=1)  # (N, 128)
    cache["concat"] = concat
    logits = concat @ params["Wfc"] + params["bfc"]
    return logits, cache


def backward(params, cache, y, logits):
    N = y.shape[0]
    C = params["bfc"].shape[0]
    # softmax cross-entropy gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    dlogits = probs / N  # (N, C)
    # fc grads
    concat = cache["concat"]
    dWfc = concat.T @ dlogits + L2 * params["Wfc"]
    dbfc = dlogits.sum(axis=0)
    dconcat = dlogits @ params["Wfc"].T  # (N, 128)
    # split per filter size
    grads = {"Wfc": dWfc.astype(np.float32), "bfc": dbfc.astype(np.float32)}
    offset = 0
    for fs in FILTER_SIZES:
        F = N_FILTERS
        dpool = dconcat[:, offset:offset+F]  # (N, F)
        offset += F
        relu = cache[f"relu_{fs}"]  # (N, 16-fs+1, F)
        max_idx = cache[f"max_idx_{fs}"]  # (N, F)
        # gradient through max pool: scatter dpool to max positions
        drelu = np.zeros_like(relu)
        for n in range(N):
            for f in range(F):
                drelu[n, max_idx[n, f], f] = dpool[n, f]
        # ReLU grad
        drelu *= (relu > 0)
        # conv grads
        emb = cache["emb"]  # (N,16,EMB_DIM)
        W = params[f"W{fs}"]
        dW = np.zeros_like(W)
        db = np.zeros_like(params[f"b{fs}"])
        for f in range(F):
            db[f] = drelu[:, :, f].sum()
            for p in range(16 - fs + 1):
                # dW[f] += sum_n drelu[n,p,f] * emb[n, p:p+fs]
                dW[f] += (drelu[:, p, f, None, None] * emb[:, p:p+fs]).sum(axis=0)
        # embedding grad (accumulate across filter sizes)
        if "dE" not in grads:
            grads["dE"] = np.zeros_like(params["E"])
        for f in range(F):
            for p in range(16 - fs + 1):
                # dE[X[:, p:p+fs]] += drelu[:, p, f] * W[f]
                # vectorized scatter-add via loop over batch (small)
                for n in range(N):
                    idx = cache["X"][n, p:p+fs]
                    grads["dE"][idx] += drelu[n, p, f] * W[f]
        grads[f"W{fs}"] = (dW + L2 * W).astype(np.float32)
        grads[f"b{fs}"] = (db + L2 * params[f"b{fs}"]).astype(np.float32)
    # add L2 to embedding grad
    grads["dE"] += L2 * params["E"]
    grads["E"] = grads.pop("dE").astype(np.float32)
    return grads


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    params = init_params(rng, C)
    # Adam state
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(params, xb, train=True)
            grads = backward(params, cache, yb, logits)
            t += 1
            for k in params:
                m, v = state[k]
                g = grads[k]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                params[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # export
    total_filters = N_FILTERS * len(FILTER_SIZES)
    out = struct.pack("<6i", 0x434E4E31, EMB_DIM, len(FILTER_SIZES), N_FILTERS, *FILTER_SIZES, C)
    out += params["E"].astype("<f4").tobytes()
    for fs in FILTER_SIZES:
        out += params[f"W{fs}"].astype("<f4").tobytes()
        out += params[f"b{fs}"].astype("<f4").tobytes()
    out += params["Wfc"].astype("<f4").tobytes()
    out += params["bfc"].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t*)wb;
    if (nw < 24 || hdr[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int emb_dim = hdr[1], n_fs = hdr[2], n_filters = hdr[3];
    int fs[4]; memcpy(fs, hdr+4, n_fs*sizeof(int32_t));
    int C = hdr[4+n_fs];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    int total_filters = n_filters * n_fs;
    size_t offset = 24 + n_fs*4; /* bytes after header */
    float *emb = (float*)(wb + offset); offset += 256 * emb_dim * 4;
    float *conv_w[4], *conv_b[4];
    for (int i = 0; i < n_fs; i++) {
        conv_w[i] = (float*)(wb + offset); offset += n_filters * fs[i] * emb_dim * 4;
        conv_b[i] = (float*)(wb + offset); offset += n_filters * 4;
    }
    float *fc_w = (float*)(wb + offset); offset += total_filters * C * 4;
    float *fc_b = (float*)(wb + offset);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_seq = malloc(16 * emb_dim * sizeof(float));
    float *pooled = malloc(total_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        /* embedding lookup */
        for (int p = 0; p < 16; p++) {
            float *dst = emb_seq + p * emb_dim;
            const float *src = emb + xi[p] * emb_dim;
            memcpy(dst, src, emb_dim * sizeof(float));
        }
        int poff = 0;
        for (int fi = 0; fi < n_fs; fi++) {
            int fsz = fs[fi];
            int valid = 16 - fsz + 1;
            for (int f = 0; f < n_filters; f++) {
                float maxv = -1e30f;
                for (int p = 0; p < valid; p++) {
                    float sum = conv_b[fi][f];
                    for (int u = 0; u < fsz; u++) {
                        const float *e = emb_seq + (p+u) * emb_dim;
                        const float *w = conv_w[fi] + (f * fsz + u) * emb_dim;
                        for (int d = 0; d < emb_dim; d++) sum += e[d] * w[d];
                    }
                    if (sum > maxv) maxv = sum;
                }
                pooled[poff++] = maxv > 0 ? maxv : 0; /* ReLU */
            }
        }
        /* fc */
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int tf = 0; tf < total_filters; tf++) sum += pooled[tf] * fc_w[tf * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```