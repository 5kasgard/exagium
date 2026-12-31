```hypothesis
Family: anomtree — decision tree on 12 handcrafted time-series features (mean, std, range, max/mean diff, level shift, autocorr1/2, zero-crossings, high-frequency energy, positive/negative spike counts). These features directly target the three anomaly types (spike, level shift, frequency change) on noisy sinusoids. A depth-5 tree captures non-linear interactions (e.g., spike+shift) with ~650 ops/item. Failure: if normal sinusoid variability makes feature distributions overlap too much, accuracy may not beat label-linear (0.9695).
```
```python
import json, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH = 5
MIN_SAMPLES = 10
N_CANDIDATES = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    n = X.shape[0]
    feats = np.zeros((n, 12), dtype=np.float32)
    for i in range(n):
        x = X[i].astype(np.float32)
        sum_x = x.sum()
        mean = sum_x / 64.0
        min_x = x.min()
        max_x = x.max()
        range_x = max_x - min_x
        sum_first = x[:32].sum()
        sum_second = x[32:].sum()
        level_shift = (sum_second / 32.0) - (sum_first / 32.0)
        centered = x - mean
        sum_sq = (centered * centered).sum()
        std = np.sqrt(sum_sq / 64.0) if sum_sq > 0 else 0.0
        diffs = np.abs(x[1:] - x[:-1])
        max_diff = diffs.max()
        mean_diff = diffs.mean()
        autocorr1_num = (centered[1:] * centered[:-1]).sum()
        autocorr2_num = (centered[2:] * centered[:-2]).sum()
        autocorr1 = autocorr1_num / sum_sq if sum_sq > 0 else 0.0
        autocorr2 = autocorr2_num / sum_sq if sum_sq > 0 else 0.0
        zero_cross = ((centered[1:] * centered[:-1]) < 0).sum()
        d2 = x[2:] - 2*x[1:-1] + x[:-2]
        high_freq = (d2 * d2).sum()
        threshold = 3.0 * std
        spike_pos = (centered > threshold).sum()
        spike_neg = (centered < -threshold).sum()
        feats[i] = [mean, std, range_x, max_diff, mean_diff, level_shift,
                    autocorr1, autocorr2, float(zero_cross), high_freq,
                    float(spike_pos), float(spike_neg)]
    return feats

def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def build_tree(X, y, depth=0):
    n = len(y)
    if depth == MAX_DEPTH or n < MIN_SAMPLES or len(np.unique(y)) == 1:
        return {'leaf': True, 'class': int(np.bincount(y).argmax())}
    best_gini = 1.0
    best_feat = -1
    best_thresh = 0.0
    for f in range(X.shape[1]):
        vals = X[:, f]
        sorted_vals = np.sort(vals)
        idxs = (np.arange(1, N_CANDIDATES+1) * n // (N_CANDIDATES + 1)).astype(int)
        cand_thresh = []
        for idx in idxs:
            if idx > 0 and idx < n and sorted_vals[idx] != sorted_vals[idx-1]:
                cand_thresh.append((sorted_vals[idx] + sorted_vals[idx-1]) * 0.5)
        cand_thresh = np.unique(cand_thresh)
        for thresh in cand_thresh:
            left_mask = vals <= thresh
            right_mask = ~left_mask
            if not left_mask.any() or not right_mask.any():
                continue
            g = (left_mask.sum() * gini(y[left_mask]) + right_mask.sum() * gini(y[right_mask])) / n
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thresh = thresh
    if best_feat == -1:
        return {'leaf': True, 'class': int(np.bincount(y).argmax())}
    left_mask = X[:, best_feat] <= best_thresh
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], depth+1)
    right = build_tree(X[right_mask], y[right_mask], depth+1)
    return {'leaf': False, 'feat': best_feat, 'thresh': best_thresh, 'left': left, 'right': right}

def flatten_tree(node, nodes):
    idx = len(nodes)
    if node['leaf']:
        nodes.append((-1, 0.0, node['class'], 0))
    else:
        nodes.append((node['feat'], node['thresh'], -1, -1))
        left_idx = flatten_tree(node['left'], nodes)
        right_idx = flatten_tree(node['right'], nodes)
        nodes[idx] = (node['feat'], node['thresh'], left_idx, right_idx)
    return idx

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X_feat = extract_features(X_bytes)
    np.random.seed(SEED)
    tree = build_tree(X_feat, y)
    nodes = []
    flatten_tree(tree, nodes)
    out = struct.pack("<3i", 0x414E4F54, 12, len(nodes))
    for feat, thresh, left, right in nodes:
        out += struct.pack("<ifii", feat, thresh, left, right)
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

typedef struct {
    int32_t feat;
    float thresh;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x414E4F54) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_features = hd[1];
    int n_nodes = hd[2];
    if (n_features != 12) { fprintf(stderr, "bad n_features\n"); return 3; }
    if (nw != 12 + n_nodes * 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 12);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float features[12];
    float centered[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float sum = 0, sum_first = 0, sum_second = 0;
        int min_v = 255, max_v = 0;
        for (int j = 0; j < 64; j++) {
            int v = xi[j];
            sum += v;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
            if (j < 32) sum_first += v; else sum_second += v;
        }
        float mean = sum / 64.0f;
        features[0] = mean;
        features[2] = max_v - min_v;
        features[5] = (sum_second / 32.0f) - (sum_first / 32.0f);
        float sum_sq = 0, max_diff = 0, mean_diff = 0;
        float autocorr1_num = 0, autocorr2_num = 0;
        int zero_cross = 0;
        float high_freq = 0;
        for (int j = 0; j < 64; j++) {
            centered[j] = xi[j] - mean;
            sum_sq += centered[j] * centered[j];
        }
        for (int j = 1; j < 64; j++) {
            float diff = xi[j] - xi[j-1];
            float adiff = fabsf(diff);
            if (adiff > max_diff) max_diff = adiff;
            mean_diff += adiff;
            autocorr1_num += centered[j] * centered[j-1];
            if (centered[j] * centered[j-1] < 0) zero_cross++;
        }
        for (int j = 2; j < 64; j++) {
            autocorr2_num += centered[j] * centered[j-2];
            float d2 = xi[j] - 2*xi[j-1] + xi[j-2];
            high_freq += d2 * d2;
        }
        mean_diff /= 63.0f;
        features[3] = max_diff;
        features[4] = mean_diff;
        features[8] = (float)zero_cross;
        features[9] = high_freq;
        float std = 0.0f;
        if (sum_sq > 0) {
            std = sqrtf(sum_sq / 64.0f);
            features[1] = std;
            features[6] = autocorr1_num / sum_sq;
            features[7] = autocorr2_num / sum_sq;
        } else {
            features[1] = 0.0f;
            features[6] = 0.0f;
            features[7] = 0.0f;
        }
        int spike_pos = 0, spike_neg = 0;
        float threshold = 3.0f * std;
        for (int j = 0; j < 64; j++) {
            if (centered[j] > threshold) spike_pos++;
            else if (centered[j] < -threshold) spike_neg++;
        }
        features[10] = (float)spike_pos;
        features[11] = (float)spike_neg;
        int node_idx = 0;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.feat == -1) {
                unsigned char cls = (unsigned char)nd.left;
                put_rec(stdout, &cls, 1);
                break;
            }
            if (features[nd.feat] <= nd.thresh) {
                node_idx = nd.left;
            } else {
                node_idx = nd.right;
            }
        }
    }
    return 0;
}
```