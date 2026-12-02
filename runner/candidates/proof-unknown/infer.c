/* Floor for minif2f (queue K123): ./infer weights.bin in.rec N -- answers every statement with the proof "?",
   which never verifies, so it scores 0 on every item. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long N = atol(argv[3]);
    unsigned char rec[5] = {1, 0, 0, 0, '?'};
    for (long i = 0; i < N; i++) fwrite(rec, 1, 5, stdout);
    return 0;
}
