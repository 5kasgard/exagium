```hypothesis
The Gated Hash-Gram model learns context-dependent interpolation of n-gram orders 1–16 via a tiny MLP, adapting to local context reliability better than fixed Kneser-Ney discounting. It stores all seen n-grams in compact sorted arrays (binary search at inference) and uses a 32-unit ReLU MLP on one-hot context to predict 16 mixing weights. Expects >0.5157 dev accuracy; if ≤0.45, gating adds no value over static interpolation.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
MAX_ORDER = 16
HIDDEN = 32
SMOOTHING = 1.0
BATCH = 64
EPOCHS = 100
LR = 1e-3

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def build_ngrams(X, y, max_order):
    ngrams = [{} for _ in range(max_order+1)]
    for i in range(len(X)):
        ctx = X[i]
        target = y[i]
        for k in range(1, max_order+1):
            key = tuple(ctx[16-k:])
            if key not in ngrams[k]:
                ngrams[k][key] = np.zeros(65, dtype=np.uint32)
            ngrams[k][key][target] += 1
    return ngrams

def ngrams_to_arrays(ngrams_dict, order):
    items = sorted(ngrams_dict.items())
    if not items:
        return np.zeros((0, order), dtype=np.uint8), np.zeros((0, 65), dtype=np.uint16)
    keys = np.array([list(k) for k,_ in items], dtype=np.uint8)
    counts = np.array([c for _,c in items], dtype=np.uint16)
    return keys, counts

def get_probs(keys, counts, ctx_suffix, smoothing=1.0):
    lo, hi = 0, len(keys)
    while lo < hi:
        mid = (lo + hi) // 2
        if np.array_equal(keys[mid], ctx_suffix):
            cnt = counts[mid].astype(np.float32)
            return (cnt + smoothing) / (cnt.sum() + 65 * smoothing)
        elif bytes(keys[mid]) < bytes(ctx_suffix):
            lo = mid + 1
        else:
            hi = mid
    return np.full(65, 1.0/65, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65
    
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_recs], dtype=np.uint8)
    n = len(X)
    
    split = int(n * 0.8)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]
    
    ngrams = build_ngrams(X_train, y_train, MAX_ORDER)
    order_arrays = []
    for k in range(1, MAX_ORDER+1):
        keys, counts = ngrams_to_arrays(ngrams[k], k)
        order_arrays.append((keys, counts))
    
    n_tune = len(X_tune)
    expert_preds = np.zeros((n_tune, MAX_ORDER, C), dtype=np.float32)
    for i in range(n_tune):
        ctx = X_tune[i]
        for k in range(1, MAX_ORDER+1):
            suffix = ctx[16-k:]
            keys, counts = order_arrays[k-1]
            expert_preds[i, k-1] = get_probs(keys, counts, suffix, SMOOTHING)
    
    mlp_in = np.zeros((n_tune, d * C), dtype=np.float32)
    for i in range(n_tune):
        for j in range(d):
            mlp_in[i, j*C + X_tune[i,j]] = 1.0
    
    rng = np.random.default_rng(SEED)
    in_dim = d * C
    out_dim = MAX_ORDER
    W1 = (rng.uniform(-1, 1, (in_dim, HIDDEN)) * np.sqrt(6.0 / in_dim)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, out_dim)) * np.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(out_dim, np.float32)
    
    mW1, vW1 = np.zeros_like(W1), np.zeros_like(W1)
    mb1, vb1 = np.zeros_like(b1), np.zeros_like(b1)
    mW2, vW2 = np.zeros_like(W2), np.zeros_like(W2)
    mb2, vb2 = np.zeros_like(b2), np.zeros_like(b2)
    t = 0
    
    for epoch in range(EPOCHS):
        order = rng.permutation(n_tune)
        for s in range(0, n_tune, BATCH):
            idx = order[s:s+BATCH]
            xb = mlp_in[idx]
            yb = y_tune[idx]
            expb = expert_preds[idx]
            
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            weights = np.exp(logits - logits.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            
            mixed = np.einsum('bk,bkc->bc', weights, expb)
            log_mixed = np.log(mixed + 1e-12)
            loss = -log_mixed[np.arange(len(yb)), yb].mean()
            
            grad_mixed = np.zeros_like(mixed)
            grad_mixed[np.arange(len(yb)), yb] = -1.0 / (mixed[np.arange(len(yb)), yb] * len(yb))
            
            grad_weights = np.einsum('bc,bkc->bk', grad_mixed, expb)
            grad_logits = weights * (grad_weights - (weights * grad_weights).sum(axis=1, keepdims=True))
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            
            gW2 = h_relu.T @ grad_logits
            gb2 = grad_logits.sum(0)
            gW1 = xb.T @ grad_h
            gb1 = grad_h.sum(0)
            
            t += 1
            for param, grad, m, v in [(W1, gW1, mW1, vW1), (b1, gb1, mb1, vb1),
                                       (W2, gW2, mW2, vW2), (b2, gb2, mb2, vb2)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    ngrams_full = build_ngrams(X, y, MAX_ORDER)
    order_arrays_full = []
    for k in range(1, MAX_ORDER+1):
        keys, counts = ngrams_to_arrays(ngrams_full[k], k)
        order_arrays_full.append((keys, counts))
    
    out = bytearray()
    out += struct.pack("<5i", 0x4748474D, d, MAX_ORDER, C, HIDDEN)
    for k in range(1, MAX_ORDER+1):
        keys, counts = order_arrays_full[k-1]
        n_entries = len(keys)
        out += struct.pack("<i", n_entries)
        for i in range(n_entries):
            out += keys[i].tobytes()
            out += counts[i].tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static int find_ngram(const unsigned char *keys, int n_entries, int order, const unsigned char *ctx_suffix, const uint16_t **out_counts) {
    int lo = 0, hi = n_entries;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        const unsigned char *entry = keys + mid * (order + 65*2);
        int cmp = memcmp(entry, ctx_suffix, order);
        if (cmp == 0) {
            *out_counts = (const uint16_t*)(entry + order);
            return 1;
        } else if (cmp < 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t*)wb;
    if (nw < 20 || hdr[0] != 0x4748474D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], max_order = hdr[2], C = hdr[3], hidden = hdr[4];
    if (d != 16 || max_order != 16 || C != 65 || hidden != 32) { fprintf(stderr, "bad header dims\n"); return 3; }
    
    unsigned char *p = wb + 20;
    const unsigned char *order_keys[16];
    int order_nentries[16];
    int order_entry_size[16];
    for (int k = 1; k <= 16; k++) {
        if (p + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        int32_t nent = *(int32_t*)p; p += 4;
        order_nentries[k-1] = nent;
        order_entry_size[k-1] = k + 65*2;
        order_keys[k-1] = p;
        p += (long)nent * order_entry_size[k-1];
    }
    float *W1 = (float*)p; p += (long)(d*C) * hidden * 4;
    float *b1 = (float*)p; p += hidden * 4;
    float *W2 = (float*)p; p += (long)hidden * max_order * 4;
    float *b2 = (float*)p; p += max_order * 4;
    if (p != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *mlp_in = malloc((d*C) * sizeof(float));
    float *hidden_buf = malloc(hidden * sizeof(float));
    float *logits = malloc(max_order * sizeof(float));
    float *weights = malloc(max_order * sizeof(float));
    float *expert_probs = malloc((long)max_order * C * sizeof(float));
    float *mixed = malloc(C * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        memset(mlp_in, 0, d*C*sizeof(float));
        for (int j = 0; j < d; j++) {
            mlp_in[j*C + xi[j]] = 1.0f;
        }
        
        for (int ord = 1; ord <= max_order; ord++) {
            float *probs = expert_probs + (ord-1)*C;
            const uint16_t *counts;
            if (find_ngram(order_keys[ord-1], order_nentries[ord-1], ord, xi + d - ord, &counts)) {
                float sum = 65.0f;
                for (int c = 0; c < C; c++) sum += counts[c];
                for (int c = 0; c < C; c++) probs[c] = (counts[c] + 1.0f) / sum;
            } else {
                for (int c = 0; c < C; c++) probs[c] = 1.0f / 65.0f;
            }
        }
        
        for (int h = 0; h < hidden; h++) {
            float sum = b1[h];
            for (int in = 0; in < d*C; in++) {
                sum += mlp_in[in] * W1[in * hidden + h];
            }
            hidden_buf[h] = sum > 0 ? sum : 0;
        }
        for (int o = 0; o < max_order; o++) {
            float sum = b2[o];
            for (int h = 0; h < hidden; h++) {
                sum += hidden_buf[h] * W2[h * max_order + o];
            }
            logits[o] = sum;
        }
        float max_logit = logits[0];
        for (int o = 1; o < max_order; o++) if (logits[o] > max_logit) max_logit = logits[o];
        float sum_exp = 0;
        for (int o = 0; o < max_order; o++) {
            weights[o] = expf(logits[o] - max_logit);
            sum_exp += weights[o];
        }
        for (int o = 0; o < max_order; o++) weights[o] /= sum_exp;
        
        for (int c = 0; c < C; c++) {
            float sum = 0;
            for (int o = 0; o < max_order; o++) {
                sum += weights[o] * expert_probs[o*C + c];
            }
            mixed[c] = sum;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (mixed[c] > mixed[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    
    return 0;
}
```