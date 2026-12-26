/* Q104: transfer/infer_tree.c range-test walker adapted to runner records.
 * Weights format unchanged: 5 little-endian int32 header fields and 5 per node.
 * Negative child encodes ~class, positive child is a later node. */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void bad(const char *why) {
    fprintf(stderr, "label-tree: %s\n", why); exit(3);
}

static uint8_t *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) bad("open");
    if (fseek(f, 0, SEEK_END)) bad("seek");
    long size = ftell(f);
    if (size < 0 || fseek(f, 0, SEEK_SET)) bad("seek");
    *n = (size_t)size;
    uint8_t *b = malloc(*n ? *n : 1);
    if (!b || fread(b, 1, *n, f) != *n) bad("read");
    fclose(f);
    return b;
}

static uint32_t u32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 |
           (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static int32_t i32(const uint8_t *p) {
    uint32_t u = u32(p);
    return (int32_t)((int64_t)u - (u > INT32_MAX ? INT64_C(4294967296) : 0));
}
typedef struct { uint16_t col; uint8_t lo, span; int32_t child[2]; } node;

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    char *end;
    errno = 0;
    long N = strtol(argv[3], &end, 10);
    if (errno || end == argv[3] || *end || N < 0) return 2;
    size_t nw, nx = 0, pos = 0;
    uint8_t *w = slurp(argv[1], &nw);
    if (nw < 20 || u32(w) != 0x54524545U) bad("header");
    int32_t d = i32(w+4), C = i32(w+8), n = i32(w+12), root = i32(w+16);
    if (d < 1 || d > 65535 || C < 1 || C > 255 || n < 0 || n >= 2048 ||
        nw != 20U + 20U*(size_t)n) bad("sizes");
    if (n ? root != 0 : root >= 0 || ~root >= C) bad("root");
    node *T = malloc((n+1U)*sizeof(*T));
    if (!T) bad("allocation");
    for (int32_t k=0; k<n; k++) {
        const uint8_t *p = w+20+20*k;
        int32_t col=i32(p), lo=i32(p+4), span=i32(p+8);
        if (col < 0 || col >= d || lo < 0 || lo > 255 || span < 0 || span > 255-lo) bad("test");
        T[k].col=(uint16_t)col; T[k].lo=(uint8_t)lo; T[k].span=(uint8_t)span;
        for (int s=0;s<2;s++) {
            int32_t c=i32(p+12+4*s);
            if (c >= 0 ? c <= k || c >= n : ~c >= C) bad("child");
            T[k].child[s]=c;
        }
    }
    free(w);
    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i=0;i<N;i++) {
        if (nx-pos < 4) bad("truncated length");
        uint32_t len=u32(x+pos); pos+=4;
        if (len!=(uint32_t)d || len>nx-pos) bad("wrong record length");
        const uint8_t *q=x+pos; pos+=len;
        int32_t k=root;
        while (k>=0) k=T[k].child[(uint8_t)(q[T[k].col]-T[k].lo)>T[k].span];
        uint8_t record[5]={1,0,0,0,(uint8_t)~k};
        if (fwrite(record,1,sizeof(record),stdout)!=sizeof(record)) bad("write");
    }
    free(x); free(T);
    return 0;
}
