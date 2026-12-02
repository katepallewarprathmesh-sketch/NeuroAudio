/* Event driven LIF inference in the shape an embedded C runtime needs.
 *
 * This is not Spine SDK code and does not claim to be. It answers one question
 * cheaply: can the topology this project exports to NIR run in plain C, int8
 * weights, event driven, with no floating point in the inner loop, on a core
 * with tens of kilobytes of RAM?
 *
 * What it shares with a vendor runtime:
 *   - one int8 weight array per layer, row = one target neuron's fan in
 *   - integer membrane state per neuron, fixed point, a shift instead of a divide
 *   - a spike is an event: a neuron that does not spike produces no multiply
 *   - reset by subtraction, which is what the digital neuron primitive does
 *
 * Build and run the smoke test (no hardware, no vendor toolchain):
 *     cc -O2 -o /tmp/spine_baseline deploy/spine/spine_micro_baseline.c
 *     /tmp/spine_baseline
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_NEURONS 512
#define NEURON_THRESHOLD 64 /* 1.0 in Q6 */
#define RESET_SUBTRACT 64

typedef struct {
    int n_in, n_out;
    const int8_t *w;             /* n_out per row, row major */
    int32_t v[MAX_NEURONS];      /* membrane potential, Q6 */
    uint8_t spike[MAX_NEURONS];  /* this step's output */
} layer_t;

/* One step. Input is the list of active input indices, which is exactly what an
 * event driven array hands you, so cost scales with spikes and not with fan in. */
static int layer_step(layer_t *L, const uint16_t *active, int n_active)
{
    int emitted = 0;
    for (int i = 0; i < n_active; i++) {
        const int8_t *row = L->w + (size_t)active[i] * L->n_out;
        for (int j = 0; j < L->n_out; j++)
            L->v[j] += row[j]; /* one int8 add per synapse per event */
    }
    for (int j = 0; j < L->n_out; j++) {
        if (L->v[j] >= NEURON_THRESHOLD) {
            L->v[j] -= RESET_SUBTRACT;
            L->spike[j] = 1;
            emitted++;
        } else {
            L->spike[j] = 0;
        }
    }
    return emitted;
}

static int cmp_i8(const void *a, const void *b)
{
    return (int)(*(const int8_t *)a) - (int)(*(const int8_t *)b);
}

int main(void)
{
    const int sizes[4] = {128, 192, 96, 50}; /* shape of the exported graph */
    layer_t L[3];
    size_t weights = 0;
    for (int l = 0; l < 3; l++) {
        L[l].n_in = sizes[l];
        L[l].n_out = sizes[l + 1];
        weights += (size_t)sizes[l] * sizes[l + 1];
    }
    printf("topology 128-192-96-50, %zu int8 weights, %zu bytes\n", weights, weights);

    int8_t *w = aligned_alloc(16, (weights + 15) & ~(size_t)15);
    if (!w)
        return 1;
    uint32_t rng = 12345u;
    for (size_t i = 0; i < weights; i++) {
        rng = rng * 1664525u + 1013904223u;
        w[i] = (int8_t)((int)((rng >> 24) & 0xff) - 128);
    }
    size_t off = 0;
    for (int l = 0; l < 3; l++) {
        L[l].w = w + off;
        off += (size_t)L[l].n_in * L[l].n_out;
        memset(L[l].v, 0, sizeof L[l].v);
    }

    uint16_t active[MAX_NEURONS], next[MAX_NEURONS];
    int steps = 100, total_spikes = 0, input_events = 0;
    for (int t = 0; t < steps; t++) {
        int n_active = 0;
        for (int i = 0; i < 128; i++) {
            rng = rng * 1664525u + 1013904223u;
            if (((rng >> 28) & 0xf) < 2)
                active[n_active++] = (uint16_t)i;
        }
        input_events += n_active;
        int prev = n_active;
        for (int l = 0; l < 3; l++) {
            int emitted = layer_step(&L[l], active, prev);
            int n_out = 0;
            for (int j = 0; j < L[l].n_out; j++)
                if (L[l].spike[j])
                    next[n_out++] = (uint16_t)j;
            memcpy(active, next, (size_t)n_out * sizeof(uint16_t));
            prev = n_out;
            total_spikes += emitted;
        }
    }
    printf("100 steps: %d input events, %d spikes on the three layers, "
           "%zu bytes of membrane state\n",
           input_events, total_spikes, 3 * (size_t)MAX_NEURONS * sizeof(int32_t));

    /* A ramped input must raise the membrane steadily: the arithmetic is checked,
     * not just compiled. 8 events of 8.0 each reach the 64 threshold exactly. */
    layer_t T;
    int8_t ramp_w[4] = {8, 8, 8, 8};
    T.n_in = 1;
    T.n_out = 4;
    T.w = ramp_w;
    memset(T.v, 0, sizeof T.v);
    uint16_t one[1] = {0};
    int fired_at = -1;
    for (int t = 0; t < 12; t++) {
        layer_step(&T, one, 1);
        if (fired_at < 0 && T.spike[0]) {
            fired_at = t;
            break;
        }
    }
    printf("ramp check: 4 neurons of weight 8.0, threshold 1.0, first spike at step %d "
           "(expected 7), membrane after reset %d (expected 0)\n",
           fired_at, T.v[0]);

    qsort(w, weights, 1, cmp_i8);
    printf("int8 range in use %d..%d\n", w[0], w[weights - 1]);

    free(w);
    return 0;
}
