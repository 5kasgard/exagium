```hypothesis
Family: label-linear-vocab (vocabulary-aware linear model). The tinyshakespeare task uses a fixed 65-character vocabulary for both input context and output. Standard linear models one-hot encode 256 byte values per position, wasting 3/4 of parameters on impossible inputs. By mapping input bytes to the 65 valid classes (storing the 256→65 lookup in weights), we cut parameters from 266k to 67k, reducing overfitting on 24k examples while keeping inference at 16 vector adds of length 65. If dev accuracy ≤ 0.3375 (label-linear), the vocabulary restriction discards signal or the input contains out-of-vocabulary bytes.
```
```python
import json, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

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
    class_chars = card["class_chars"]
    C = card["classes"]
    d = card["input"]["bytes"]
    V = len(class_chars)

    byte_to_idx = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    X_idx = byte_to_idx[X_bytes]
    assert np.all(X_idx != 255), "Unknown byte in training input"

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, V, C)) * np.sqrt(6.0 / V)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    num_epochs = min(MAX_EPOCHS, (SAMPLES + n - 1) // n)
    for _ in range(num_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_idx[idx]
            yb = y[idx]
            B = xb.shape[0]

            scores = np.tile(b, (B, 1))
            for j in range(d):
                scores += W[j, xb[:, j], :]

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            grad = probs
            grad[np.arange(B), yb] -= 1.0
            grad /= B

            db = grad.sum(axis=0)
            dW = np.zeros_like(W)
            for j in range(d):
                np.add.at(dW[j], xb[:, j], grad)

            dW += L2 * W
            db += L2 * b

            t += 1
            for param, grad, m, v in [(W, dW, mW, vW), (b, db, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    header = struct.pack('<4I', 0x564C4E31, d, V, C)
    mapping_bytes = byte_to_idx.tobytes()
    W_flat = W.astype('<f4').ravel()
    b_flat = b.astype('<f4')
    out = header + mapping_bytes + W_flat.tobytes() + b_flat.tobytes()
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wdata = slurp(argv[1], &nw);
    if (nw < 16 + 256) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wdata;
    if (hd[0] != 0x564C4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], V = hd[2], C = hd[3];
    if (d != 16 || V != 65 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    const unsigned char *byte_to_idx = wdata + 16;
    const float *W = (const float *)(wdata + 16 + 256);
    const float *b = W + (long)d * V * C;

    long expected = 16 + 256 + 4L * ((long)d * V * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, b, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char idx = byte_to_idx[xi[j]];
            if (idx >= V) { fprintf(stderr, "unknown byte at pos %d\n", j); return 3; }
            const float *w_row = W + ((long)j * V + idx) * C;
            for (int c = 0; c < C; c++) scores[c] += w_row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```