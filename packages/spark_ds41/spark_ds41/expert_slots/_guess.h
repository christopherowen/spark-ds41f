/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * How likely a guessed expert is to be needed, learned while serving.
 *
 * While a layer runs, the next layer's router scores its rows and names the best
 * GUESS_RANKS experts of each. A row uses the best topk. Three things tell how sure one of
 * these experts is: its rank, its distance to the border between the last place in use and
 * the first one that is not, and how sure guesses for that layer usually are. A logistic
 * model turns them into a chance. Once the layer's real routes are known, every guess that
 * was not in memory anyway moves the model a little (AdaGrad with a decaying memory, so
 * that it keeps learning when the text changes).
 */
#ifndef SPARK_DS41_GUESS_H
#define SPARK_DS41_GUESS_H

#include <math.h>

#define GUESS_CAPSULE "vllm.expert_slots.guess"
#define GUESS_RANKS 8
#define GUESS_ROWS 128
#define GUESS_EXPERTS 1024
#define GUESS_SHAPE 3 /* features of the distance to the border */
#define GUESS_RATE 0.15f
#define GUESS_MEMORY 0.9995f

typedef struct {
    int layers;
    float rank[GUESS_RANKS], shape[GUESS_SHAPE], *layer;
    float rank_g2[GUESS_RANKS], shape_g2[GUESS_SHAPE], *layer_g2;
    /* The last guess, until its layer's routes are known. */
    int noted_layer, noted_rows;
    long long noted_tick;
    int32_t expert[GUESS_ROWS][GUESS_RANKS]; /* -1: none, or in memory when guessed */
    float x[GUESS_ROWS][GUESS_RANKS][GUESS_SHAPE];
    float chance[GUESS_ROWS][GUESS_RANKS];
    uint64_t judged, right;
    double expected;
} guess_t;

static void guess_free(PyObject *capsule) {
    guess_t *g = (guess_t *)PyCapsule_GetPointer(capsule, GUESS_CAPSULE);
    if (g != NULL) {
        free(g->layer);
        free(g->layer_g2);
        free(g);
    }
}

/* open_guess(layers): a model that has seen nothing. It starts from the plain hit rates a
 * router has on the state one layer earlier; a few seconds of serving replace them. */
static PyObject *py_open_guess(PyObject *self, PyObject *args) {
    (void)self;
    static const float start[GUESS_RANKS] = {1.7f, 0.9f, 0.2f, -0.4f, -0.9f, -1.4f, -1.9f, -2.4f};
    int layers = 0;
    if (!PyArg_ParseTuple(args, "i", &layers)) return NULL;
    if (layers <= 0) {
        PyErr_SetString(PyExc_ValueError, "a guess needs layers");
        return NULL;
    }
    guess_t *g = (guess_t *)calloc(1, sizeof(guess_t));
    if (g != NULL) {
        g->layer = (float *)calloc((size_t)layers, sizeof(float));
        g->layer_g2 = (float *)calloc((size_t)layers, sizeof(float));
    }
    if (g == NULL || g->layer == NULL || g->layer_g2 == NULL) {
        if (g != NULL) {
            free(g->layer);
            free(g->layer_g2);
        }
        free(g);
        return PyErr_NoMemory();
    }
    g->layers = layers;
    g->noted_layer = -1;
    memcpy(g->rank, start, sizeof(start));
    PyObject *capsule = PyCapsule_New(g, GUESS_CAPSULE, guess_free);
    if (capsule == NULL) {
        free(g->layer);
        free(g->layer_g2);
        free(g);
    }
    return capsule;
}

static inline bool guess_row_live(int row, unsigned long long lo, unsigned long long hi) {
    return row < 64 ? ((lo >> row) & 1ull) != 0ull : ((hi >> (row - 64)) & 1ull) != 0ull;
}

/* guess_experts(guess, layer, tick, experts, scores, rows, columns, topk, live_lo, live_hi,
 * expert_to_slot, num_experts, least): the experts that some live row probably needs and
 * that are not in memory, as int32 ids and float32 chances, the surest first, down to the
 * chance ``least``. experts and scores are int32 and float32 [rows, columns], each row by
 * falling score. */
static PyObject *py_guess_experts(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    int layer = 0, rows = 0, columns = 0, topk = 0, num_experts = 0;
    long long tick = 0;
    unsigned long long experts_ptr = 0, scores_ptr = 0, live_lo = 0, live_hi = 0, slots_ptr = 0;
    float least = 0.0f;
    if (!PyArg_ParseTuple(args, "OiLKKiiiKKKif", &capsule, &layer, &tick, &experts_ptr, &scores_ptr,
                          &rows, &columns, &topk, &live_lo, &live_hi, &slots_ptr, &num_experts, &least)) {
        return NULL;
    }
    guess_t *g = (guess_t *)PyCapsule_GetPointer(capsule, GUESS_CAPSULE);
    if (g == NULL) return NULL;
    if (layer < 0 || layer >= g->layers || rows < 0 || rows > GUESS_ROWS || columns <= 0 ||
        columns > GUESS_RANKS || topk <= 0 || topk > columns || num_experts <= 0 ||
        num_experts > GUESS_EXPERTS) {
        PyErr_SetString(PyExc_ValueError, "guess_experts geometry out of range");
        return NULL;
    }
    const int32_t *experts = (const int32_t *)(uintptr_t)experts_ptr;
    const float *scores = (const float *)(uintptr_t)scores_ptr;
    const int32_t *slots = (const int32_t *)(uintptr_t)slots_ptr;
    float none[GUESS_EXPERTS]; /* log of the chance that no row needs the expert */
    int32_t found[GUESS_ROWS * GUESS_RANKS];
    uint64_t seen[GUESS_EXPERTS / 64] = {0};
    int count = 0;
    for (int r = 0; r < rows; r++) {
        const int32_t *ids = experts + (size_t)r * (size_t)columns;
        const float *s = scores + (size_t)r * (size_t)columns;
        bool live = guess_row_live(r, live_lo, live_hi);
        float border = topk < columns ? 0.5f * (s[topk - 1] + s[topk]) : s[columns - 1];
        float spread = s[0] - s[columns - 1];
        if (!(spread > 1e-3f)) spread = 1e-3f;
        for (int k = 0; k < GUESS_RANKS; k++) {
            g->expert[r][k] = -1;
            if (!live || k >= columns) continue;
            int32_t e = ids[k];
            float gap = s[k] - border;
            if (e < 0 || e >= num_experts || slots[e] >= 0 || !isfinite(gap)) continue;
            float near = 10.0f * gap;
            near = near > 10.0f ? 10.0f : near < -10.0f ? -10.0f : near;
            float bend = near > 3.0f ? 3.0f : near < -3.0f ? -3.0f : near;
            float *x = g->x[r][k];
            x[0] = near;
            x[1] = 4.0f * gap / spread;
            x[2] = bend * fabsf(bend);
            float z = g->rank[k] + 0.5f * g->layer[layer];
            for (int i = 0; i < GUESS_SHAPE; i++) z += g->shape[i] * x[i];
            float p = 1.0f / (1.0f + expf(-z));
            g->expert[r][k] = e;
            g->chance[r][k] = p;
            uint64_t bit = 1ull << (e & 63);
            if ((seen[e >> 6] & bit) == 0ull) {
                seen[e >> 6] |= bit;
                none[e] = 0.0f;
                found[count++] = e;
            }
            none[e] += log1pf(-(p < 0.999f ? p : 0.999f));
        }
    }
    g->noted_layer = layer;
    g->noted_rows = rows;
    g->noted_tick = tick;
    float chance[GUESS_ROWS * GUESS_RANKS];
    int kept = 0;
    for (int i = 0; i < count; i++) {
        int32_t e = found[i];
        float p = -expm1f(none[e]);
        if (!(p >= least)) continue;
        int j = kept++;
        for (; j > 0 && (chance[j - 1] < p || (chance[j - 1] == p && found[j - 1] > e)); j--) {
            chance[j] = chance[j - 1];
            found[j] = found[j - 1];
        }
        chance[j] = p;
        found[j] = e;
    }
    return Py_BuildValue("y#y#", (const char *)found, (Py_ssize_t)kept * (Py_ssize_t)sizeof(int32_t),
                         (const char *)chance, (Py_ssize_t)kept * (Py_ssize_t)sizeof(float));
}

static inline void guess_move(float *w, float *g2, float gradient) {
    *g2 = *g2 * GUESS_MEMORY + gradient * gradient;
    if (*g2 > 0.0f) *w += GUESS_RATE * gradient / sqrtf(*g2 + 1e-6f);
}

/* learn_guess(guess, layer, tick, routes, is_int64, rows, topk): compare the last guess with
 * the routes of its layer, if they are of the call right after it; returns how many experts
 * were judged. */
static PyObject *py_learn_guess(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    int layer = 0, is_int64 = 0, rows = 0, topk = 0;
    long long tick = 0;
    unsigned long long routes_ptr = 0;
    if (!PyArg_ParseTuple(args, "OiLKiii", &capsule, &layer, &tick, &routes_ptr, &is_int64, &rows, &topk)) {
        return NULL;
    }
    guess_t *g = (guess_t *)PyCapsule_GetPointer(capsule, GUESS_CAPSULE);
    if (g == NULL) return NULL;
    bool same = g->noted_layer == layer && g->noted_tick + 1 == tick;
    g->noted_layer = -1;
    if (!same || topk <= 0) return PyLong_FromLong(0);
    if (rows > g->noted_rows) rows = g->noted_rows;
    float rank[GUESS_RANKS] = {0}, shape[GUESS_SHAPE] = {0}, offset = 0.0f;
    unsigned ranks_seen = 0u;
    long judged = 0;
    for (int r = 0; r < rows; r++) {
        size_t row = (size_t)r * (size_t)topk;
        for (int k = 0; k < GUESS_RANKS; k++) {
            int32_t e = g->expert[r][k];
            if (e < 0) continue;
            bool live = false, used = false;
            for (int i = 0; i < topk; i++) {
                int64_t route = is_int64 ? ((const int64_t *)(uintptr_t)routes_ptr)[row + (size_t)i]
                                         : (int64_t)((const int32_t *)(uintptr_t)routes_ptr)[row + (size_t)i];
                live |= route >= 0;
                used |= route == (int64_t)e;
            }
            if (!live) break; /* the row pads the batch */
            float miss = (used ? 1.0f : 0.0f) - g->chance[r][k];
            rank[k] += miss;
            ranks_seen |= 1u << k;
            offset += 0.5f * miss;
            for (int i = 0; i < GUESS_SHAPE; i++) shape[i] += miss * g->x[r][k][i];
            judged++;
            g->right += used ? 1u : 0u;
            g->expected += (double)g->chance[r][k];
        }
    }
    if (judged > 0) {
        for (int k = 0; k < GUESS_RANKS; k++) {
            if ((ranks_seen >> k) & 1u) guess_move(&g->rank[k], &g->rank_g2[k], rank[k]);
        }
        for (int i = 0; i < GUESS_SHAPE; i++) guess_move(&g->shape[i], &g->shape_g2[i], shape[i]);
        guess_move(&g->layer[layer], &g->layer_g2[layer], offset);
        g->judged += (uint64_t)judged;
    }
    return PyLong_FromLong(judged);
}

/* guess_stats(guess): experts judged, how many were needed, and how many were expected to be. */
static PyObject *py_guess_stats(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *capsule = NULL;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    guess_t *g = (guess_t *)PyCapsule_GetPointer(capsule, GUESS_CAPSULE);
    if (g == NULL) return NULL;
    return Py_BuildValue("KKd", (unsigned long long)g->judged, (unsigned long long)g->right, g->expected);
}

#endif
