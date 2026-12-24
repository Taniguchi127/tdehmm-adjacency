/* Swap Markov chain over a visit sequence (used for the visit-order surrogates).
   Two positions are chosen uniformly and swapped if no state then follows itself. The proposal is symmetric, so the
   stationary distribution is uniform over all sequences with the same number of visits to each state and no repeats.
   Build: cc -O3 -shared -fPIC -o libswap.so swap_mcmc.c */
#include <stdint.h>
static uint64_t st;
static inline uint64_t rnd(void) { st ^= st >> 12; st ^= st << 25; st ^= st >> 27; return st * 2685821657736338717ULL; }
static inline int bad(const int64_t *w, long n, long t) { return t >= 0 && t < n - 1 && w[t] == w[t + 1]; }
void seed(uint64_t s) { st = s ? s : 88172645463325252ULL; }
long run(int64_t *w, long n, long iters) {
    long acc = 0;
    for (long it = 0; it < iters; it++) {
        long i = (long)(rnd() % (uint64_t)n), j = (long)(rnd() % (uint64_t)n);
        if (w[i] == w[j]) continue;
        int64_t a = w[i]; w[i] = w[j]; w[j] = a;
        if (bad(w, n, i - 1) || bad(w, n, i) || bad(w, n, j - 1) || bad(w, n, j)) { a = w[i]; w[i] = w[j]; w[j] = a; }
        else acc++;
    }
    return acc;
}
