#include <stdint.h>
#include <omp.h>
#include <string.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "weights.h"

// Store 32 blocks of 32 weights as sixteen planes of packed FP16 pairs.
void citron_bf16_planes(const ggml_bf16_t *src, ggml_fp16_t *dest, size_t count) {
    float block[1024];
    ggml_fp16_t half[1024];
    for (size_t i = 0; i < count; i += 1024) {
        ggml_bf16_to_fp32_row(src + i, block, 1024);
        ggml_fp32_to_fp16_row(block, half, 1024);
        for (int lane = 0; lane < 32; lane++)
            for (int pair = 0; pair < 16; pair++)
                memcpy(dest + i + (pair * 32 + lane) * 2, half + lane * 32 + pair * 2, 2 * sizeof(*half));
    }
}

// File-backed embedding rows share the OS page cache with the model loader.
#ifdef _WIN32
/* Windows: a read-only view of the file. The view keeps the file open, so the
   mapping handle is closed at once and Ruby may close the descriptor. */
void *citron_map_weights(int fd, size_t bytes) {
    HANDLE file = (HANDLE)_get_osfhandle(fd);
    if (file == INVALID_HANDLE_VALUE) return NULL;
    HANDLE mapping = CreateFileMappingA(file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mapping) return NULL;
    void *base = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, bytes);
    CloseHandle(mapping);
    return base;
}
void citron_prefetch_wait(void);
void citron_unmap_weights(void *base, size_t bytes) { (void)bytes; citron_prefetch_wait(); UnmapViewOfFile(base); }
static size_t citron_page_size(void) { SYSTEM_INFO info; GetSystemInfo(&info); return info.dwPageSize; }
static void citron_will_need(void *page, size_t length) {
    WIN32_MEMORY_RANGE_ENTRY range = {page, length};
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
}
#else
void *citron_map_weights(int fd, size_t bytes) {
    void *base = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    return base == MAP_FAILED ? NULL : base;
}
void citron_prefetch_wait(void);
void citron_unmap_weights(void *base, size_t bytes) { citron_prefetch_wait(); munmap(base, bytes); }
static size_t citron_page_size(void) { return (size_t)getpagesize(); }
static void citron_will_need(void *page, size_t length) { madvise(page, length, MADV_WILLNEED); }
#endif

/* N-gram rows ahead of the GPU (after horrified-dev/citron 4c757bb, with a Windows path). Every prompt token reads
   16 rows of the n-gram table in the second model file (about 22 GB), which seldom stays in the page cache. While
   the GPU works on one prompt batch, a background thread asks the OS for the pages of the next batch's rows, so
   the gather that follows finds them in memory. The request is advisory: rows that did not arrive are read by the
   gather as before. */
typedef struct { const uint8_t *table; size_t stride; uint32_t *ids; int count; } CitronAhead;

static int citron_cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

static void citron_prefetch_now(CitronAhead *a) {
    size_t page = citron_page_size();
    qsort(a->ids, (size_t)a->count, sizeof(uint32_t), citron_cmp_u32);
    uintptr_t start = 0, end = 0;
    for (int i = 0; i < a->count; ++i) {
        uintptr_t row = (uintptr_t)(a->table + (size_t)a->ids[i] * a->stride);
        uintptr_t first = row - row % page, last = row + a->stride;
        if (end && first <= end + page) { if (last > end) end = last; continue; }
        if (end) citron_will_need((void *)start, end - start);
        start = first; end = last;
    }
    if (end) citron_will_need((void *)start, end - start);
}

#ifdef _WIN32
static HANDLE citron_ahead_thread;
static DWORD WINAPI citron_ahead_main(LPVOID arg) { citron_prefetch_now(arg); return 0; }
#else
#include <pthread.h>
static pthread_t citron_ahead_thread;
static int citron_ahead_running;
static void *citron_ahead_main(void *arg) { citron_prefetch_now(arg); return NULL; }
#endif
static CitronAhead citron_ahead;

void citron_prefetch_wait(void) {
#ifdef _WIN32
    if (!citron_ahead_thread) return;
    WaitForSingleObject(citron_ahead_thread, INFINITE);
    CloseHandle(citron_ahead_thread);
    citron_ahead_thread = NULL;
#else
    if (!citron_ahead_running) return;
    pthread_join(citron_ahead_thread, NULL);
    citron_ahead_running = 0;
#endif
    free(citron_ahead.ids);
    citron_ahead.ids = NULL;
}

int citron_prefetch_rows(const uint8_t *table, int type, int cols, uint32_t rows, const uint32_t *ids, int count) {
    for (int i = 0; i < count; ++i) if (ids[i] >= rows) return -1;
    citron_prefetch_wait();
    if (count <= 0) return 0;
    uint32_t *copy = malloc((size_t)count * sizeof(*copy));
    if (!copy) return 0;
    memcpy(copy, ids, (size_t)count * sizeof(*copy));
    citron_ahead = (CitronAhead){table, ggml_row_size(type, cols), copy, count};
#ifdef _WIN32
    citron_ahead_thread = CreateThread(NULL, 0, citron_ahead_main, &citron_ahead, 0, NULL);
    if (!citron_ahead_thread) { free(copy); citron_ahead.ids = NULL; }
#else
    if (pthread_create(&citron_ahead_thread, NULL, citron_ahead_main, &citron_ahead)) { free(copy); citron_ahead.ids = NULL; }
    else citron_ahead_running = 1;
#endif
    return 0;
}

int citron_gather_rows(const uint8_t *table, int type, int cols, uint32_t rows,
                   const uint32_t *ids, int count, int copies, float *out, int prefetch) {
    ggml_to_float_t decode = ggml_get_type_traits(type)->to_float;
    if (!decode && type != GGML_TYPE_F32) return -1;
    size_t stride = ggml_row_size(type, cols);
    for (int i = 0; i < count; ++i) if (ids[i] >= rows) return -1;
    if (prefetch && count > 1) {
        // Let independent file reads overlap before consuming a speculative block.
        size_t page_size = citron_page_size();
        for (int i = 0; i < count; ++i) {
            uintptr_t row = (uintptr_t)(table + ids[i] * stride);
            uintptr_t page = row - row % page_size;
            citron_will_need((void *)page, row - page + stride);
        }
    }
    int threads = omp_get_max_threads();
    if (threads > 8) threads = 8;
    #pragma omp parallel for schedule(static) num_threads(threads) if(count >= 256 && (size_t)count*cols >= 262144)
    for (int i = 0; i < count; ++i) {
        float *row = out + (size_t)i * copies * cols;
        const uint8_t *src = table + ids[i] * stride;
        if (decode) decode(src, row, cols);
        else memcpy(row, src, cols * sizeof(float));
        for (int j = 1; j < copies; ++j)
            memcpy(row + (size_t)j * cols, row, cols * sizeof(float));
    }
    return 0;
}

// Construct the per-ngram indices directly in the format consumed by gather.
// Unsigned arithmetic implements the model's modulo-2^64 hash.
void citron_ple_rows(const uint32_t *ids, size_t count, uint32_t *history, size_t depth,
                 const uint64_t *multipliers, const uint32_t *offsets, const uint32_t *sizes,
                 size_t per_gram, uint32_t eos, uint32_t *rows) {
    for (size_t t = 0; t < count; t++) {
        uint64_t mixed = ids[t] * multipliers[0];
        for (size_t d = 0; d < depth; d++) {
            mixed ^= history[d] * multipliers[d+1];
            for (size_t j = 0; j < per_gram; j++) {
                size_t head = d * per_gram + j;
                *rows++ = offsets[head] + mixed % sizes[head];
            }
        }
        for (size_t d = depth; d > 1; d--) history[d-1] = ids[t] == eos ? eos : history[d-2];
        history[0] = ids[t];
    }
}
