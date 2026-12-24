/*
 * dsv41_nvme.c — High-throughput async NVMe expert reader for DeepSeek-V4.1-Flash-1214.
 *
 * Adapted from `nemo_nvme.c` with native variable-size `(offset, len)` range batch
 * submission (`dsv41_nvme_submit_ranges_prio`) for DSV4.1's variable-K EXL3 blobs
 * (`4.26 MiB` .. `10.59 MiB`, 4096B-aligned) while preserving fixed-slot batch reads.
 *
 * Dual-backend C11 static library (zero mandatory external link dependencies):
 *   1. Raw Linux io_uring syscalls (__NR_io_uring_setup / __NR_io_uring_enter)
 *      when prefer_uring != 0 and the kernel permits io_uring.
 *   2. Persistent lock-free dual-priority pthread O_DIRECT pread worker pool
 *      (Vyukov bounded MPMC ring + futex wakeup + 128 KiB BIO stripe splitting)
 *      as automatic fallback when io_uring is disabled or unavailable.
 */

#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/futex.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif

#define DSV41_PAGE_SIZE      4096U
#define DSV41_PAGE_MASK      ((uintptr_t)(DSV41_PAGE_SIZE - 1U))
#define DSV41_MAX_BATCHES    512U
#define DSV41_BATCH_MASK     (DSV41_MAX_BATCHES - 1U)
#define DSV41_TASK_RING_SIZE 16384U
#define DSV41_TASK_RING_MASK (DSV41_TASK_RING_SIZE - 1U)
#define DSV41_URING_SQ_SIZE  512U
#define DSV41_URING_MAX_REQS 8192U
#define DSV41_MAX_RW_CHUNK   ((size_t)0x7ffff000UL)
#define DSV41_MIN_THREADS    1
#define DSV41_MAX_THREADS    64
#define DSV41_DEFAULT_THREADS 24
#define DSV41_DEFAULT_SPIN   512
#define DSV41_DEFAULT_WAIT_SPIN 256

enum {
  BATCH_FREE     = 0U,
  BATCH_INFLIGHT = 1U,
  BATCH_DONE     = 2U,
};

enum {
  BACKEND_PREAD_POOL = 0,
  BACKEND_IO_URING   = 1,
};

typedef struct {
  _Alignas(64) _Atomic uint64_t batch_id;
  _Atomic uint32_t state;
  _Atomic int32_t remaining;
  _Atomic int32_t error;
  _Atomic int32_t cancelled;
  _Atomic int32_t waiters;
} batch_slot_t;

typedef struct {
  _Atomic uint64_t seq;
  batch_slot_t *batch;
  uint64_t offset;
  uint8_t *dst;
  size_t len;
  int use_direct;
} task_slot_t;

typedef struct {
  task_slot_t *slots;
  _Alignas(64) _Atomic uint64_t enqueue_pos;
  _Alignas(64) _Atomic uint64_t dequeue_pos;
} task_ring_t;

typedef struct {
  batch_slot_t *batch;
  uint64_t offset;
  uint8_t *dst;
  size_t remaining;
  int use_direct;
} uring_req_t;

typedef struct dsv41_nvme dsv41_nvme_t;

struct dsv41_nvme {
  int fd_direct;
  int fd_buffered;
  int backend;
  size_t slot_bytes; /* 0 = variable-range mode */
  uint64_t file_size;

  _Alignas(64) _Atomic uint64_t next_batch_id;
  batch_slot_t batches[DSV41_MAX_BATCHES];

  /* --- Backend 1: io_uring --- */
  int ring_fd;
  void *sq_ring_ptr;
  size_t sq_ring_sz;
  void *cq_ring_ptr;
  size_t cq_ring_sz;
  int single_mmap;
  struct io_uring_sqe *sqes;
  size_t sqes_sz;

  _Atomic uint32_t *sq_head;
  _Atomic uint32_t *sq_tail;
  uint32_t *sq_ring_mask;
  uint32_t *sq_ring_entries;
  uint32_t *sq_array;

  _Atomic uint32_t *cq_head;
  _Atomic uint32_t *cq_tail;
  uint32_t *cq_ring_mask;
  struct io_uring_cqe *cqes;

  pthread_mutex_t sq_mu;
  pthread_mutex_t cq_mu;
  pthread_mutex_t req_mu;
  uring_req_t *uring_reqs;
  uint32_t *req_free_stack;
  uint32_t req_free_top;

  /* --- Backend 2: persistent lock-free pthread pool (multi-ring io_uring OR O_DIRECT pread) --- */
  int use_worker_uring;
  int uring_batch;
  int n_threads;
  int spin_iters;
  int wait_spin_iters;
  int chunk_env_explicit;
  size_t multi_chunk_pages;
  pthread_t *threads;
  task_ring_t hi_ring;
  task_ring_t lo_ring;

  _Alignas(64) _Atomic uint32_t work_epoch;
  _Atomic int32_t sleeping_workers;
  _Atomic int32_t shutdown;
};

/* ------------------------------------------------------------------------- */
/* Low-level helpers                                                         */
/* ------------------------------------------------------------------------- */

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ volatile("yield" ::: "memory");
#else
  sched_yield();
#endif
}

static inline void futex_wait_u32(_Atomic uint32_t *addr, uint32_t expected) {
  for (;;) {
    long r = syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAIT_PRIVATE, expected, NULL, NULL, 0);
    if (r == 0) return;
    if (errno == EAGAIN) return;
    if (errno == EINTR) {
      if (atomic_load_explicit(addr, memory_order_acquire) != expected) return;
      continue;
    }
    return;
  }
}

static inline void futex_wake_u32(_Atomic uint32_t *addr, int count) {
  (void)syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAKE_PRIVATE, count, NULL, NULL, 0);
}

static inline int sys_io_uring_setup(uint32_t entries, struct io_uring_params *p) {
  return (int)syscall(__NR_io_uring_setup, entries, p);
}

static inline int sys_io_uring_enter(int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
  return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

static int uring_kernel_allowed(void) {
  int fd = open("/proc/sys/kernel/io_uring_disabled", O_RDONLY | O_CLOEXEC);
  if (fd < 0) return 1;
  char buf[32];
  ssize_t n = read(fd, buf, sizeof(buf) - 1);
  close(fd);
  if (n <= 0) return 1;
  buf[n] = '\0';
  long val = strtol(buf, NULL, 10);
  if (val == 0) return 1;
  if (val == 1 && geteuid() == 0) return 1;
  return 0;
}

static inline void batch_record_error(batch_slot_t *b, int32_t err) {
  int32_t expected = 0;
  (void)atomic_compare_exchange_strong_explicit(
      &b->error, &expected, err, memory_order_acq_rel, memory_order_relaxed);
}

static inline void batch_item_done(batch_slot_t *b) {
  if (atomic_fetch_sub_explicit(&b->remaining, 1, memory_order_acq_rel) == 1) {
    atomic_store_explicit(&b->state, BATCH_DONE, memory_order_release);
    if (atomic_load_explicit(&b->waiters, memory_order_seq_cst) > 0) {
      futex_wake_u32(&b->state, INT_MAX);
    }
  }
}

/* ------------------------------------------------------------------------- */
/* Aligned allocation API                                                    */
/* ------------------------------------------------------------------------- */

void *dsv41_nvme_alloc_aligned(size_t nbytes) {
  size_t alloc_sz = (nbytes == 0)
                        ? (size_t)DSV41_PAGE_SIZE
                        : ((nbytes + (DSV41_PAGE_SIZE - 1U)) & ~(size_t)(DSV41_PAGE_SIZE - 1U));
  void *ptr = NULL;
  int rc = posix_memalign(&ptr, DSV41_PAGE_SIZE, alloc_sz);
  if (rc != 0 || !ptr) {
    errno = rc ? rc : ENOMEM;
    return NULL;
  }
#ifdef MADV_HUGEPAGE
  if (alloc_sz >= (2U * 1024U * 1024U)) {
    (void)madvise(ptr, alloc_sz, MADV_HUGEPAGE);
  }
#endif
  return ptr;
}

void dsv41_nvme_free_aligned(void *p) {
  free(p);
}

/* ------------------------------------------------------------------------- */
/* Backend 1: raw io_uring                                                   */
/* ------------------------------------------------------------------------- */

static int uring_req_alloc(dsv41_nvme_t *ctx, uint32_t *out_idx) {
  pthread_mutex_lock(&ctx->req_mu);
  if (ctx->req_free_top == 0) {
    pthread_mutex_unlock(&ctx->req_mu);
    return 0;
  }
  *out_idx = ctx->req_free_stack[--ctx->req_free_top];
  pthread_mutex_unlock(&ctx->req_mu);
  return 1;
}

static void uring_req_free(dsv41_nvme_t *ctx, uint32_t idx) {
  pthread_mutex_lock(&ctx->req_mu);
  ctx->req_free_stack[ctx->req_free_top++] = idx;
  pthread_mutex_unlock(&ctx->req_mu);
}

static void uring_submit_req_list(dsv41_nvme_t *ctx, const uint32_t *req_ids, uint32_t n) {
  uint32_t done = 0;
  while (done < n) {
    pthread_mutex_lock(&ctx->sq_mu);
    uint32_t tail = atomic_load_explicit(ctx->sq_tail, memory_order_relaxed);
    uint32_t head = atomic_load_explicit(ctx->sq_head, memory_order_acquire);
    uint32_t cap = *ctx->sq_ring_entries;
    uint32_t mask = *ctx->sq_ring_mask;
    uint32_t avail = cap - (tail - head);
    uint32_t push = n - done;
    if (push > avail) push = avail;

    for (uint32_t i = 0; i < push; i++) {
      uint32_t ridx = req_ids[done + i];
      uring_req_t *req = &ctx->uring_reqs[ridx];
      uint32_t sq_idx = (tail + i) & mask;
      struct io_uring_sqe *sqe = &ctx->sqes[sq_idx];
      memset(sqe, 0, sizeof(*sqe));
      sqe->opcode = IORING_OP_READ;
      sqe->fd = (req->use_direct && ctx->fd_direct >= 0) ? ctx->fd_direct : ctx->fd_buffered;
      sqe->off = req->offset;
      sqe->addr = (uint64_t)(uintptr_t)req->dst;
      size_t chunk = req->remaining > DSV41_MAX_RW_CHUNK ? DSV41_MAX_RW_CHUNK : req->remaining;
      sqe->len = (uint32_t)chunk;
      sqe->user_data = (uint64_t)ridx;
      ctx->sq_array[sq_idx] = sq_idx;
    }

    if (push > 0) {
      atomic_store_explicit(ctx->sq_tail, tail + push, memory_order_release);
      uint32_t rem = push;
      while (rem > 0) {
        int r = sys_io_uring_enter(ctx->ring_fd, rem, 0, 0);
        if (r > 0) {
          rem -= (uint32_t)r;
        } else if (r < 0 && errno == EINTR) {
          continue;
        } else if (r < 0 && (errno == EBUSY || errno == EAGAIN)) {
          sched_yield();
          continue;
        } else {
          int err = (r < 0 && errno != 0) ? -errno : -EIO;
          uint32_t failed_start = done + (push - rem);
          for (uint32_t k = failed_start; k < done + push; k++) {
            uint32_t ridx = req_ids[k];
            batch_slot_t *b = ctx->uring_reqs[ridx].batch;
            batch_record_error(b, err);
            uring_req_free(ctx, ridx);
            batch_item_done(b);
          }
          break;
        }
      }
      done += push;
    }
    pthread_mutex_unlock(&ctx->sq_mu);

    if (push == 0) {
      (void)sys_io_uring_enter(ctx->ring_fd, 0, 1, IORING_ENTER_GETEVENTS);
      sched_yield();
    }
  }
}

static uint32_t uring_drain_cqes(dsv41_nvme_t *ctx) {
  uint32_t retries[64];
  uint32_t total_reaped = 0;

  for (;;) {
    uint32_t n_retries = 0;
    uint32_t reaped_this_pass = 0;

    pthread_mutex_lock(&ctx->cq_mu);
    uint32_t head = atomic_load_explicit(ctx->cq_head, memory_order_relaxed);
    uint32_t tail = atomic_load_explicit(ctx->cq_tail, memory_order_acquire);
    uint32_t mask = *ctx->cq_ring_mask;

    while (head != tail && n_retries < 64U) {
      struct io_uring_cqe *cqe = &ctx->cqes[head & mask];
      uint32_t ridx = (uint32_t)cqe->user_data;
      int32_t res = cqe->res;
      head++;
      reaped_this_pass++;

      uring_req_t *req = &ctx->uring_reqs[ridx];
      if (atomic_load_explicit(&req->batch->cancelled, memory_order_acquire)) {
        batch_slot_t *b = req->batch;
        uring_req_free(ctx, ridx);
        batch_item_done(b);
      } else if (res > 0) {
        size_t got = (size_t)res;
        if (got >= req->remaining) {
          batch_slot_t *b = req->batch;
          uring_req_free(ctx, ridx);
          batch_item_done(b);
        } else {
          req->offset += got;
          req->dst += got;
          req->remaining -= got;
          retries[n_retries++] = ridx;
        }
      } else if (res == -EINVAL && req->use_direct) {
        req->use_direct = 0;
        retries[n_retries++] = ridx;
      } else if (res == -EAGAIN || res == -EINTR) {
        retries[n_retries++] = ridx;
      } else {
        batch_slot_t *b = req->batch;
        int32_t err = (res == 0) ? -EIO : res;
        batch_record_error(b, err);
        uring_req_free(ctx, ridx);
        batch_item_done(b);
      }
    }

    if (reaped_this_pass > 0) {
      atomic_store_explicit(ctx->cq_head, head, memory_order_release);
    }
    int more = (head != atomic_load_explicit(ctx->cq_tail, memory_order_acquire));
    pthread_mutex_unlock(&ctx->cq_mu);

    total_reaped += reaped_this_pass;
    if (n_retries > 0) {
      uring_submit_req_list(ctx, retries, n_retries);
    }
    if (!more && n_retries == 0) break;
  }

  return total_reaped;
}

static int uring_init(dsv41_nvme_t *ctx) {
  if (!uring_kernel_allowed()) return -EPERM;

  struct io_uring_params params;
  memset(&params, 0, sizeof(params));
  params.flags = IORING_SETUP_CQSIZE;
  params.cq_entries = DSV41_URING_SQ_SIZE * 2U;

  int ring_fd = sys_io_uring_setup(DSV41_URING_SQ_SIZE, &params);
  if (ring_fd < 0 && errno == EINVAL) {
    memset(&params, 0, sizeof(params));
    ring_fd = sys_io_uring_setup(DSV41_URING_SQ_SIZE, &params);
  }
  if (ring_fd < 0) return -errno;

  size_t sq_sz = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
  size_t cq_sz = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
  int single = (params.features & IORING_FEAT_SINGLE_MMAP) ? 1 : 0;
  if (single && cq_sz > sq_sz) sq_sz = cq_sz;

  void *sq_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
  if (sq_ptr == MAP_FAILED) {
    int err = -errno;
    close(ring_fd);
    return err;
  }

  void *cq_ptr = sq_ptr;
  if (!single) {
    cq_ptr = mmap(NULL, cq_sz, PROT_READ | PROT_WRITE,
                  MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
    if (cq_ptr == MAP_FAILED) {
      int err = -errno;
      munmap(sq_ptr, sq_sz);
      close(ring_fd);
      return err;
    }
  }

  size_t sqes_sz = params.sq_entries * sizeof(struct io_uring_sqe);
  struct io_uring_sqe *sqes = mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE,
                                   MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
  if (sqes == MAP_FAILED) {
    int err = -errno;
    if (!single) munmap(cq_ptr, cq_sz);
    munmap(sq_ptr, sq_sz);
    close(ring_fd);
    return err;
  }

  uring_req_t *reqs = calloc(DSV41_URING_MAX_REQS, sizeof(uring_req_t));
  uint32_t *free_stack = malloc(DSV41_URING_MAX_REQS * sizeof(uint32_t));
  if (!reqs || !free_stack) {
    free(reqs);
    free(free_stack);
    munmap(sqes, sqes_sz);
    if (!single) munmap(cq_ptr, cq_sz);
    munmap(sq_ptr, sq_sz);
    close(ring_fd);
    return -ENOMEM;
  }
  for (uint32_t i = 0; i < DSV41_URING_MAX_REQS; i++) {
    free_stack[i] = (DSV41_URING_MAX_REQS - 1U) - i;
  }

  ctx->ring_fd = ring_fd;
  ctx->sq_ring_ptr = sq_ptr;
  ctx->sq_ring_sz = sq_sz;
  ctx->cq_ring_ptr = cq_ptr;
  ctx->cq_ring_sz = cq_sz;
  ctx->single_mmap = single;
  ctx->sqes = sqes;
  ctx->sqes_sz = sqes_sz;

  ctx->sq_head = (_Atomic uint32_t *)((uint8_t *)sq_ptr + params.sq_off.head);
  ctx->sq_tail = (_Atomic uint32_t *)((uint8_t *)sq_ptr + params.sq_off.tail);
  ctx->sq_ring_mask = (uint32_t *)((uint8_t *)sq_ptr + params.sq_off.ring_mask);
  ctx->sq_ring_entries = (uint32_t *)((uint8_t *)sq_ptr + params.sq_off.ring_entries);
  ctx->sq_array = (uint32_t *)((uint8_t *)sq_ptr + params.sq_off.array);

  ctx->cq_head = (_Atomic uint32_t *)((uint8_t *)cq_ptr + params.cq_off.head);
  ctx->cq_tail = (_Atomic uint32_t *)((uint8_t *)cq_ptr + params.cq_off.tail);
  ctx->cq_ring_mask = (uint32_t *)((uint8_t *)cq_ptr + params.cq_off.ring_mask);
  ctx->cqes = (struct io_uring_cqe *)((uint8_t *)cq_ptr + params.cq_off.cqes);

  ctx->uring_reqs = reqs;
  ctx->req_free_stack = free_stack;
  ctx->req_free_top = DSV41_URING_MAX_REQS;
  pthread_mutex_init(&ctx->sq_mu, NULL);
  pthread_mutex_init(&ctx->cq_mu, NULL);
  pthread_mutex_init(&ctx->req_mu, NULL);
  return 0;
}

static void uring_destroy(dsv41_nvme_t *ctx) {
  if (ctx->ring_fd >= 0) {
    close(ctx->ring_fd);
    ctx->ring_fd = -1;
  }
  if (ctx->sqes && ctx->sqes != MAP_FAILED) {
    munmap(ctx->sqes, ctx->sqes_sz);
    ctx->sqes = NULL;
  }
  if (!ctx->single_mmap && ctx->cq_ring_ptr && ctx->cq_ring_ptr != MAP_FAILED) {
    munmap(ctx->cq_ring_ptr, ctx->cq_ring_sz);
  }
  if (ctx->sq_ring_ptr && ctx->sq_ring_ptr != MAP_FAILED) {
    munmap(ctx->sq_ring_ptr, ctx->sq_ring_sz);
  }
  ctx->sq_ring_ptr = NULL;
  ctx->cq_ring_ptr = NULL;
  free(ctx->uring_reqs);
  free(ctx->req_free_stack);
  ctx->uring_reqs = NULL;
  ctx->req_free_stack = NULL;
  pthread_mutex_destroy(&ctx->sq_mu);
  pthread_mutex_destroy(&ctx->cq_mu);
  pthread_mutex_destroy(&ctx->req_mu);
}

/* ------------------------------------------------------------------------- */
/* Backend 2: Persistent lock-free dual-priority pthread O_DIRECT pool       */
/* ------------------------------------------------------------------------- */

static int ring_try_enqueue(task_ring_t *r, batch_slot_t *batch,
                            uint64_t offset, uint8_t *dst, size_t len, int use_direct) {
  uint64_t pos = atomic_load_explicit(&r->enqueue_pos, memory_order_relaxed);
  for (;;) {
    task_slot_t *cell = &r->slots[pos & DSV41_TASK_RING_MASK];
    uint64_t seq = atomic_load_explicit(&cell->seq, memory_order_acquire);
    intptr_t diff = (intptr_t)seq - (intptr_t)pos;
    if (diff == 0) {
      if (atomic_compare_exchange_weak_explicit(
              &r->enqueue_pos, &pos, pos + 1,
              memory_order_relaxed, memory_order_relaxed)) {
        cell->batch = batch;
        cell->offset = offset;
        cell->dst = dst;
        cell->len = len;
        cell->use_direct = use_direct;
        atomic_store_explicit(&cell->seq, pos + 1, memory_order_release);
        return 1;
      }
    } else if (diff < 0) {
      return 0;
    } else {
      pos = atomic_load_explicit(&r->enqueue_pos, memory_order_relaxed);
    }
  }
}

static int ring_try_dequeue(task_ring_t *r, task_slot_t *out) {
  uint64_t pos = atomic_load_explicit(&r->dequeue_pos, memory_order_relaxed);
  for (;;) {
    task_slot_t *cell = &r->slots[pos & DSV41_TASK_RING_MASK];
    uint64_t seq = atomic_load_explicit(&cell->seq, memory_order_acquire);
    intptr_t diff = (intptr_t)seq - (intptr_t)(pos + 1);
    if (diff == 0) {
      if (atomic_compare_exchange_weak_explicit(
              &r->dequeue_pos, &pos, pos + 1,
              memory_order_relaxed, memory_order_relaxed)) {
        out->batch = cell->batch;
        out->offset = cell->offset;
        out->dst = cell->dst;
        out->len = cell->len;
        out->use_direct = cell->use_direct;
        atomic_store_explicit(&cell->seq, pos + DSV41_TASK_RING_SIZE, memory_order_release);
        return 1;
      }
    } else if (diff < 0) {
      return 0;
    } else {
      pos = atomic_load_explicit(&r->dequeue_pos, memory_order_relaxed);
    }
  }
}

static inline int pool_try_dequeue(dsv41_nvme_t *ctx, task_slot_t *out) {
  if (ring_try_dequeue(&ctx->hi_ring, out)) return 1;
  if (ring_try_dequeue(&ctx->lo_ring, out)) return 1;
  return 0;
}

static void execute_pread_task(dsv41_nvme_t *ctx, const task_slot_t *t) {
  if (atomic_load_explicit(&t->batch->cancelled, memory_order_acquire)) {
    batch_item_done(t->batch);
    return;
  }

  int use_direct = t->use_direct && (ctx->fd_direct >= 0);
  int fd = use_direct ? ctx->fd_direct : ctx->fd_buffered;
  size_t done = 0;
  int32_t err = 0;

  while (done < t->len) {
    if (atomic_load_explicit(&t->batch->cancelled, memory_order_acquire)) {
      err = 0;
      break;
    }
    size_t want = t->len - done;
    if (want > DSV41_MAX_RW_CHUNK) want = DSV41_MAX_RW_CHUNK;
    ssize_t r = pread(fd, t->dst + done, want, (off_t)(t->offset + done));
    if (r > 0) {
      done += (size_t)r;
    } else if (r == 0) {
      err = -EIO;
      break;
    } else {
      int e = errno;
      if (e == EINTR) continue;
      if (e == EINVAL && use_direct) {
        use_direct = 0;
        fd = ctx->fd_buffered;
        continue;
      }
      err = -e;
      break;
    }
  }

  if (err != 0) {
    batch_record_error(t->batch, err);
  }
  batch_item_done(t->batch);
}

typedef struct {
  int fd;
  void *sq_ptr;
  size_t sq_sz;
  void *cq_ptr;
  size_t cq_sz;
  int single_mmap;
  struct io_uring_sqe *sqes;
  size_t sqes_sz;
  _Atomic uint32_t *sq_head;
  _Atomic uint32_t *sq_tail;
  uint32_t *sq_mask;
  uint32_t *sq_array;
  _Atomic uint32_t *cq_head;
  _Atomic uint32_t *cq_tail;
  uint32_t *cq_mask;
  struct io_uring_cqe *cqes;
} worker_uring_t;

static int worker_uring_init(worker_uring_t *r) {
  memset(r, 0, sizeof(*r));
  r->fd = -1;
  struct io_uring_params p;
  memset(&p, 0, sizeof(p));
  int fd = sys_io_uring_setup(16U, &p);
  if (fd < 0) return -errno;

  size_t sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
  size_t cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
  int single = (p.features & IORING_FEAT_SINGLE_MMAP) ? 1 : 0;
  if (single && cq_sz > sq_sz) sq_sz = cq_sz;

  void *sq_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
  if (sq_ptr == MAP_FAILED) { close(fd); return -errno; }
  void *cq_ptr = single ? sq_ptr : mmap(NULL, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
  if (cq_ptr == MAP_FAILED) { munmap(sq_ptr, sq_sz); close(fd); return -errno; }
  size_t sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
  struct io_uring_sqe *sqes = mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
  if (sqes == MAP_FAILED) {
    if (!single) munmap(cq_ptr, cq_sz);
    munmap(sq_ptr, sq_sz);
    close(fd);
    return -errno;
  }

  r->fd = fd;
  r->sq_ptr = sq_ptr; r->sq_sz = sq_sz;
  r->cq_ptr = cq_ptr; r->cq_sz = cq_sz;
  r->single_mmap = single;
  r->sqes = sqes; r->sqes_sz = sqes_sz;
  r->sq_head = (_Atomic uint32_t *)((uint8_t *)sq_ptr + p.sq_off.head);
  r->sq_tail = (_Atomic uint32_t *)((uint8_t *)sq_ptr + p.sq_off.tail);
  r->sq_mask = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.ring_mask);
  r->sq_array = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.array);
  r->cq_head = (_Atomic uint32_t *)((uint8_t *)cq_ptr + p.cq_off.head);
  r->cq_tail = (_Atomic uint32_t *)((uint8_t *)cq_ptr + p.cq_off.tail);
  r->cq_mask = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.ring_mask);
  r->cqes = (struct io_uring_cqe *)((uint8_t *)cq_ptr + p.cq_off.cqes);
  return 0;
}

static void worker_uring_destroy(worker_uring_t *r) {
  if (r->sqes) munmap(r->sqes, r->sqes_sz);
  if (r->cq_ptr && !r->single_mmap) munmap(r->cq_ptr, r->cq_sz);
  if (r->sq_ptr) munmap(r->sq_ptr, r->sq_sz);
  if (r->fd >= 0) close(r->fd);
  r->fd = -1;
}

static void execute_worker_uring_batch(dsv41_nvme_t *ctx, worker_uring_t *r, task_slot_t *tasks, int n) {
  int active = 0;
  uint32_t tail = atomic_load_explicit(r->sq_tail, memory_order_relaxed);
  uint32_t smask = *r->sq_mask;

  for (int i = 0; i < n; i++) {
    if (atomic_load_explicit(&tasks[i].batch->cancelled, memory_order_acquire)) {
      batch_item_done(tasks[i].batch);
      continue;
    }
    int use_dir = tasks[i].use_direct && (ctx->fd_direct >= 0);
    int fd = use_dir ? ctx->fd_direct : ctx->fd_buffered;
    uint32_t sq_idx = (tail + (uint32_t)active) & smask;
    struct io_uring_sqe *sqe = &r->sqes[sq_idx];
    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_READ;
    sqe->fd = fd;
    sqe->off = tasks[i].offset;
    sqe->addr = (uint64_t)(uintptr_t)tasks[i].dst;
    sqe->len = (uint32_t)(tasks[i].len > DSV41_MAX_RW_CHUNK ? DSV41_MAX_RW_CHUNK : tasks[i].len);
    sqe->user_data = (uint64_t)i;
    r->sq_array[sq_idx] = sq_idx;
    active++;
  }
  if (active == 0) return;

  atomic_store_explicit(r->sq_tail, tail + (uint32_t)active, memory_order_release);
  int rem_sub = active;
  while (rem_sub > 0) {
    int rc = sys_io_uring_enter(r->fd, (uint32_t)rem_sub, (uint32_t)rem_sub, IORING_ENTER_GETEVENTS);
    if (rc > 0) {
      rem_sub -= rc;
    } else if (rc < 0 && errno == EINTR) {
      continue;
    } else {
      break;
    }
  }

  int reaped = 0;
  uint32_t cmask = *r->cq_mask;
  while (reaped < active) {
    uint32_t ch = atomic_load_explicit(r->cq_head, memory_order_relaxed);
    uint32_t ct = atomic_load_explicit(r->cq_tail, memory_order_acquire);
    if (ch == ct) {
      (void)sys_io_uring_enter(r->fd, 0, (uint32_t)(active - reaped), IORING_ENTER_GETEVENTS);
      continue;
    }
    while (ch != ct) {
      struct io_uring_cqe *cqe = &r->cqes[ch & cmask];
      int idx = (int)cqe->user_data;
      int32_t res = cqe->res;
      ch++;
      reaped++;
      task_slot_t *t = &tasks[idx];
      if (res > 0 && (size_t)res == t->len) {
        batch_item_done(t->batch);
      } else if (res > 0 && (size_t)res < t->len) {
        t->offset += (size_t)res;
        t->dst += (size_t)res;
        t->len -= (size_t)res;
        execute_pread_task(ctx, t);
      } else {
        execute_pread_task(ctx, t);
      }
    }
    atomic_store_explicit(r->cq_head, ch, memory_order_release);
  }
}

static void *pread_worker_main(void *arg) {
  dsv41_nvme_t *ctx = (dsv41_nvme_t *)arg;
  task_slot_t tasks[8];
  int spin_iters = ctx->spin_iters;
  worker_uring_t wr;
  int has_uring = (ctx->use_worker_uring && worker_uring_init(&wr) == 0) ? 1 : 0;

  for (;;) {
    int n = 0;
    if (pool_try_dequeue(ctx, &tasks[0])) {
      n = 1;
    } else {
      for (int spin = 0; spin < spin_iters; spin++) {
        cpu_relax();
        if (pool_try_dequeue(ctx, &tasks[0])) {
          n = 1;
          break;
        }
        if (atomic_load_explicit(&ctx->shutdown, memory_order_acquire)) break;
      }
    }

    if (n > 0) {
      if (has_uring) {
        int ub = ctx->uring_batch;
        while (n < ub && pool_try_dequeue(ctx, &tasks[n])) n++;
        execute_worker_uring_batch(ctx, &wr, tasks, n);
      } else {
        execute_pread_task(ctx, &tasks[0]);
      }
      continue;
    }

    uint32_t ep = atomic_load_explicit(&ctx->work_epoch, memory_order_acquire);
    atomic_fetch_add_explicit(&ctx->sleeping_workers, 1, memory_order_seq_cst);

    if (pool_try_dequeue(ctx, &tasks[0])) {
      atomic_fetch_sub_explicit(&ctx->sleeping_workers, 1, memory_order_relaxed);
      if (has_uring) {
        int ub = ctx->uring_batch;
        n = 1;
        while (n < ub && pool_try_dequeue(ctx, &tasks[n])) n++;
        execute_worker_uring_batch(ctx, &wr, tasks, n);
      } else {
        execute_pread_task(ctx, &tasks[0]);
      }
      continue;
    }

    if (atomic_load_explicit(&ctx->shutdown, memory_order_acquire)) {
      atomic_fetch_sub_explicit(&ctx->sleeping_workers, 1, memory_order_relaxed);
      while (pool_try_dequeue(ctx, &tasks[0])) {
        execute_pread_task(ctx, &tasks[0]);
      }
      break;
    }

    futex_wait_u32(&ctx->work_epoch, ep);
    atomic_fetch_sub_explicit(&ctx->sleeping_workers, 1, memory_order_relaxed);
  }

  if (has_uring) worker_uring_destroy(&wr);
  return NULL;
}

static int task_ring_init(task_ring_t *r) {
  task_slot_t *slots = calloc(DSV41_TASK_RING_SIZE, sizeof(task_slot_t));
  if (!slots) return -ENOMEM;
  for (uint64_t i = 0; i < DSV41_TASK_RING_SIZE; i++) {
    atomic_init(&slots[i].seq, i);
  }
  r->slots = slots;
  atomic_init(&r->enqueue_pos, 0);
  atomic_init(&r->dequeue_pos, 0);
  return 0;
}

static void task_ring_destroy(task_ring_t *r) {
  free(r->slots);
  r->slots = NULL;
}

static const char *getenv_pair(const char *a, const char *b) {
  const char *v = getenv(a);
  if (v && *v) return v;
  return getenv(b);
}

static int pread_pool_init(dsv41_nvme_t *ctx, int n_threads) {
  if (n_threads <= 0) n_threads = DSV41_DEFAULT_THREADS;
  if (n_threads < DSV41_MIN_THREADS) n_threads = DSV41_MIN_THREADS;
  if (n_threads > DSV41_MAX_THREADS) n_threads = DSV41_MAX_THREADS;

  int spin_iters = DSV41_DEFAULT_SPIN;
  const char *spin_env = getenv_pair("DSV41_NVME_SPIN", "NEMO_NVME_SPIN");
  if (spin_env && *spin_env) {
    long v = strtol(spin_env, NULL, 10);
    if (v >= 0 && v <= 1000000) spin_iters = (int)v;
  }
  int wait_spin_iters = DSV41_DEFAULT_WAIT_SPIN;
  const char *wspin_env = getenv_pair("DSV41_NVME_WAIT_SPIN", "NEMO_NVME_WAIT_SPIN");
  if (wspin_env && *wspin_env) {
    long v = strtol(wspin_env, NULL, 10);
    if (v >= 0 && v <= 1000000) wait_spin_iters = (int)v;
  }
  size_t multi_chunk_pages = 32U; /* 128 KiB default (matches NVMe MDTS=128K, zero straggler tail!) */
  int chunk_env_explicit = 0;
  const char *chunk_env = getenv_pair("DSV41_NVME_CHUNK_KB", "NEMO_NVME_CHUNK_KB");
  if (chunk_env && *chunk_env) {
    long v = strtol(chunk_env, NULL, 10);
    if (v >= 16 && v <= 16384) {
      multi_chunk_pages = (size_t)(v / 4);
      chunk_env_explicit = 1;
    }
  }
  const char *thr_env = getenv_pair("DSV41_NVME_THREADS", "NEMO_NVME_THREADS");
  if (thr_env && *thr_env) {
    long v = strtol(thr_env, NULL, 10);
    if (v >= DSV41_MIN_THREADS && v <= DSV41_MAX_THREADS) n_threads = (int)v;
  }

  if (task_ring_init(&ctx->hi_ring) != 0) {
    return -ENOMEM;
  }
  if (task_ring_init(&ctx->lo_ring) != 0) {
    task_ring_destroy(&ctx->hi_ring);
    return -ENOMEM;
  }
  pthread_t *threads = calloc((size_t)n_threads, sizeof(pthread_t));
  if (!threads) {
    task_ring_destroy(&ctx->lo_ring);
    task_ring_destroy(&ctx->hi_ring);
    return -ENOMEM;
  }

  ctx->threads = threads;
  ctx->n_threads = n_threads;
  ctx->spin_iters = spin_iters;
  ctx->wait_spin_iters = wait_spin_iters;
  ctx->chunk_env_explicit = chunk_env_explicit;
  ctx->multi_chunk_pages = multi_chunk_pages;
  atomic_init(&ctx->work_epoch, 0);
  atomic_init(&ctx->sleeping_workers, 0);
  atomic_init(&ctx->shutdown, 0);

  int started = 0;
  for (int i = 0; i < n_threads; i++) {
    int rc = pthread_create(&threads[i], NULL, pread_worker_main, ctx);
    if (rc != 0) {
      atomic_store_explicit(&ctx->shutdown, 1, memory_order_seq_cst);
      atomic_fetch_add_explicit(&ctx->work_epoch, 1, memory_order_seq_cst);
      futex_wake_u32(&ctx->work_epoch, INT_MAX);
      for (int j = 0; j < started; j++) pthread_join(threads[j], NULL);
      task_ring_destroy(&ctx->lo_ring);
      task_ring_destroy(&ctx->hi_ring);
      free(threads);
      ctx->threads = NULL;
      ctx->n_threads = 0;
      return -rc;
    }
    started++;
  }
  return 0;
}

static void pread_pool_destroy(dsv41_nvme_t *ctx) {
  if (ctx->threads && ctx->n_threads > 0) {
    atomic_store_explicit(&ctx->shutdown, 1, memory_order_seq_cst);
    atomic_fetch_add_explicit(&ctx->work_epoch, 1, memory_order_seq_cst);
    futex_wake_u32(&ctx->work_epoch, INT_MAX);
    for (int i = 0; i < ctx->n_threads; i++) {
      pthread_join(ctx->threads[i], NULL);
    }
  }
  free(ctx->threads);
  task_ring_destroy(&ctx->lo_ring);
  task_ring_destroy(&ctx->hi_ring);
  ctx->threads = NULL;
  ctx->n_threads = 0;
}

/* ------------------------------------------------------------------------- */
/* Public C API                                                              */
/* ------------------------------------------------------------------------- */

dsv41_nvme_t *dsv41_nvme_open(const char *path, size_t slot_bytes, int n_threads, int prefer_uring) {
  if (!path) {
    errno = EINVAL;
    return NULL;
  }

  int fd_buf = open(path, O_RDONLY | O_CLOEXEC);
  if (fd_buf < 0) return NULL;

  struct stat st;
  if (fstat(fd_buf, &st) != 0) {
    int saved = errno;
    close(fd_buf);
    errno = saved;
    return NULL;
  }

  int fd_dir = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);

  dsv41_nvme_t *ctx = NULL;
  if (posix_memalign((void **)&ctx, 64, sizeof(dsv41_nvme_t)) != 0 || !ctx) {
    if (fd_dir >= 0) close(fd_dir);
    close(fd_buf);
    errno = ENOMEM;
    return NULL;
  }
  memset(ctx, 0, sizeof(dsv41_nvme_t));
  ctx->fd_direct = fd_dir;
  ctx->fd_buffered = fd_buf;
  ctx->ring_fd = -1;
  ctx->slot_bytes = slot_bytes;
  ctx->file_size = (st.st_size > 0) ? (uint64_t)st.st_size : 0;
  atomic_init(&ctx->next_batch_id, 1);

  for (uint32_t i = 0; i < DSV41_MAX_BATCHES; i++) {
    atomic_init(&ctx->batches[i].batch_id, 0);
    atomic_init(&ctx->batches[i].state, BATCH_FREE);
    atomic_init(&ctx->batches[i].remaining, 0);
    atomic_init(&ctx->batches[i].error, 0);
    atomic_init(&ctx->batches[i].cancelled, 0);
    atomic_init(&ctx->batches[i].waiters, 0);
  }

  /* Prefer multi-ring per-worker io_uring when kernel allows it (DSV41_NVME_URING=0 forces pread_pool). */
  const char *uring_env = getenv_pair("DSV41_NVME_URING", "NEMO_NVME_URING");
  int allow_uring = (uring_env && strcmp(uring_env, "0") == 0) ? 0 : 1;
  ctx->use_worker_uring = (prefer_uring && allow_uring && uring_kernel_allowed()) ? 1 : 0;
  ctx->uring_batch = 2;
  const char *ub_env = getenv_pair("DSV41_NVME_URING_BATCH", "NEMO_NVME_URING_BATCH");
  if (ub_env && *ub_env) {
    long v = strtol(ub_env, NULL, 10);
    if (v >= 1 && v <= 8) ctx->uring_batch = (int)v;
  }

  int rc = pread_pool_init(ctx, n_threads);
  if (rc != 0) {
    if (ctx->fd_direct >= 0) close(ctx->fd_direct);
    close(ctx->fd_buffered);
    free(ctx);
    errno = -rc;
    return NULL;
  }
  ctx->backend = BACKEND_PREAD_POOL;
  return ctx;
}

void dsv41_nvme_close(dsv41_nvme_t *ctx) {
  if (!ctx) return;
  if (ctx->backend == BACKEND_IO_URING) {
    uring_destroy(ctx);
  } else {
    pread_pool_destroy(ctx);
  }
  if (ctx->fd_direct >= 0) close(ctx->fd_direct);
  if (ctx->fd_buffered >= 0) close(ctx->fd_buffered);
  free(ctx);
}

const char *dsv41_nvme_backend(dsv41_nvme_t *ctx) {
  if (!ctx) return "none";
  if (ctx->backend == BACKEND_IO_URING) return "io_uring";
  return ctx->use_worker_uring ? "io_uring_pool" : "pread_pool";
}

int dsv41_nvme_is_direct(dsv41_nvme_t *ctx) {
  if (!ctx) return 0;
  return (ctx->fd_direct >= 0 && (ctx->slot_bytes == 0 || ((ctx->slot_bytes & DSV41_PAGE_MASK) == 0))) ? 1 : 0;
}

int dsv41_nvme_num_threads(dsv41_nvme_t *ctx) {
  if (!ctx) return 0;
  return (ctx->backend == BACKEND_PREAD_POOL) ? ctx->n_threads : 0;
}

static inline int item_range_can_direct(const dsv41_nvme_t *ctx, uint64_t off, size_t len, const void *dst) {
  return (ctx->fd_direct >= 0) &&
         (len > 0U) &&
         (((uintptr_t)dst & DSV41_PAGE_MASK) == 0U) &&
         ((len & DSV41_PAGE_MASK) == 0U) &&
         ((off & (uint64_t)DSV41_PAGE_MASK) == 0U);
}

static inline int stripes_for_range(size_t len, size_t max_chunk_pages) {
  if (len == 0U) return 0;
  if ((len & DSV41_PAGE_MASK) == 0U) {
    size_t pages = len >> 12;
    if (pages > max_chunk_pages) {
      return (int)((pages + max_chunk_pages - 1U) / max_chunk_pages);
    }
  }
  return 1;
}

static batch_slot_t *alloc_batch_slot(dsv41_nvme_t *ctx, uint64_t *out_bid) {
  uint64_t bid = atomic_fetch_add_explicit(&ctx->next_batch_id, 1, memory_order_acq_rel);
  if (bid == 0) {
    bid = atomic_fetch_add_explicit(&ctx->next_batch_id, 1, memory_order_acq_rel);
  }
  batch_slot_t *b = &ctx->batches[bid & DSV41_BATCH_MASK];
  if (atomic_load_explicit(&b->state, memory_order_acquire) != BATCH_FREE) {
    errno = EAGAIN;
    return NULL;
  }
  atomic_store_explicit(&b->error, 0, memory_order_relaxed);
  atomic_store_explicit(&b->cancelled, 0, memory_order_relaxed);
  atomic_store_explicit(&b->waiters, 0, memory_order_relaxed);
  atomic_store_explicit(&b->remaining, 0, memory_order_relaxed);
  atomic_store_explicit(&b->batch_id, bid, memory_order_relaxed);
  *out_bid = bid;
  return b;
}

uint64_t dsv41_nvme_submit_ranges_prio(dsv41_nvme_t *ctx,
                                       const uint64_t *offsets,
                                       const size_t *lengths,
                                       void *const *dst_ptrs,
                                       int count,
                                       int low_prio) {
  if (!ctx || count < 0 || (count > 0 && (!offsets || !lengths || !dst_ptrs))) {
    errno = EINVAL;
    return 0;
  }

  uint64_t bid = 0;
  batch_slot_t *b = alloc_batch_slot(ctx, &bid);
  if (!b) return 0;

  if (count == 0) {
    atomic_store_explicit(&b->state, BATCH_DONE, memory_order_release);
    return bid;
  }

  size_t max_chunk_pages = ctx->multi_chunk_pages ? ctx->multi_chunk_pages : 32U;
  int total_stripes = 0;
  for (int i = 0; i < count; i++) {
    total_stripes += stripes_for_range(lengths[i], max_chunk_pages);
  }
  if (total_stripes == 0) {
    atomic_store_explicit(&b->state, BATCH_DONE, memory_order_release);
    return bid;
  }

  atomic_store_explicit(&b->remaining, total_stripes, memory_order_relaxed);
  atomic_store_explicit(&b->state, BATCH_INFLIGHT, memory_order_release);

  if (ctx->backend == BACKEND_IO_URING) {
    uint32_t req_chunk[128];
    uint32_t n_chunk = 0;
    for (int i = 0; i < count; i++) {
      size_t len = lengths[i];
      if (len == 0U) continue;
      uint64_t base_off = offsets[i];
      uint8_t *base_dst = (uint8_t *)dst_ptrs[i];
      int direct = item_range_can_direct(ctx, base_off, len, base_dst);
      int n_stripes = stripes_for_range(len, max_chunk_pages);
      size_t total_pages = len >> 12;
      for (int s = 0; s < n_stripes; s++) {
        uint32_t ridx = 0;
        while (!uring_req_alloc(ctx, &ridx)) {
          if (n_chunk > 0) {
            uring_submit_req_list(ctx, req_chunk, n_chunk);
            n_chunk = 0;
          }
          if (uring_drain_cqes(ctx) == 0) {
            (void)sys_io_uring_enter(ctx->ring_fd, 0, 1, IORING_ENTER_GETEVENTS);
            (void)uring_drain_cqes(ctx);
          }
        }
        size_t byte_off = 0;
        size_t byte_len = len;
        if (n_stripes > 1) {
          size_t p0 = (size_t)s * max_chunk_pages;
          size_t p1 = p0 + max_chunk_pages;
          if (p1 > total_pages) p1 = total_pages;
          byte_off = p0 << 12;
          byte_len = (p1 - p0) << 12;
        }
        uring_req_t *req = &ctx->uring_reqs[ridx];
        req->batch = b;
        req->offset = base_off + byte_off;
        req->dst = base_dst + byte_off;
        req->remaining = byte_len;
        req->use_direct = direct;
        req_chunk[n_chunk++] = ridx;
        if (n_chunk == 128U) {
          uring_submit_req_list(ctx, req_chunk, n_chunk);
          n_chunk = 0;
        }
      }
    }
    if (n_chunk > 0) {
      uring_submit_req_list(ctx, req_chunk, n_chunk);
    }
    return bid;
  }

  task_ring_t *target_ring = low_prio ? &ctx->lo_ring : &ctx->hi_ring;
  for (int i = 0; i < count; i++) {
    size_t len = lengths[i];
    if (len == 0U) continue;
    uint64_t base_off = offsets[i];
    uint8_t *base_dst = (uint8_t *)dst_ptrs[i];
    int direct = item_range_can_direct(ctx, base_off, len, base_dst);
    int n_stripes = stripes_for_range(len, max_chunk_pages);
    size_t total_pages = len >> 12;
    for (int s = 0; s < n_stripes; s++) {
      size_t byte_off = 0;
      size_t byte_len = len;
      if (n_stripes > 1) {
        size_t p0 = (size_t)s * max_chunk_pages;
        size_t p1 = p0 + max_chunk_pages;
        if (p1 > total_pages) p1 = total_pages;
        byte_off = p0 << 12;
        byte_len = (p1 - p0) << 12;
      }
      while (!ring_try_enqueue(target_ring, b, base_off + byte_off, base_dst + byte_off, byte_len, direct)) {
        atomic_fetch_add_explicit(&ctx->work_epoch, 1, memory_order_seq_cst);
        if (atomic_load_explicit(&ctx->sleeping_workers, memory_order_seq_cst) > 0) {
          futex_wake_u32(&ctx->work_epoch, ctx->n_threads);
        }
        sched_yield();
      }
    }
  }

  atomic_fetch_add_explicit(&ctx->work_epoch, 1, memory_order_seq_cst);
  if (atomic_load_explicit(&ctx->sleeping_workers, memory_order_seq_cst) > 0) {
    int wake_n = total_stripes < ctx->n_threads ? total_stripes : ctx->n_threads;
    futex_wake_u32(&ctx->work_epoch, wake_n);
  }
  return bid;
}

uint64_t dsv41_nvme_submit_ranges(dsv41_nvme_t *ctx,
                                  const uint64_t *offsets,
                                  const size_t *lengths,
                                  void *const *dst_ptrs,
                                  int count) {
  return dsv41_nvme_submit_ranges_prio(ctx, offsets, lengths, dst_ptrs, count, 0);
}

uint64_t dsv41_nvme_submit_batch_prio(dsv41_nvme_t *ctx, const uint64_t *slot_indices,
                                      void *const *dst_ptrs, int count, int low_prio) {
  if (!ctx || ctx->slot_bytes == 0 || count < 0 || (count > 0 && (!slot_indices || !dst_ptrs))) {
    errno = EINVAL;
    return 0;
  }
  if (count == 0) {
    return dsv41_nvme_submit_ranges_prio(ctx, NULL, NULL, NULL, 0, low_prio);
  }

  uint64_t stack_offs[128];
  size_t stack_lens[128];
  uint64_t *offs = stack_offs;
  size_t *lens = stack_lens;
  if (count > 128) {
    offs = (uint64_t *)malloc((size_t)count * sizeof(uint64_t));
    lens = (size_t *)malloc((size_t)count * sizeof(size_t));
    if (!offs || !lens) {
      free(offs);
      free(lens);
      errno = ENOMEM;
      return 0;
    }
  }
  for (int i = 0; i < count; i++) {
    offs[i] = slot_indices[i] * (uint64_t)ctx->slot_bytes;
    lens[i] = ctx->slot_bytes;
  }
  uint64_t bid = dsv41_nvme_submit_ranges_prio(ctx, offs, lens, dst_ptrs, count, low_prio);
  if (count > 128) {
    free(offs);
    free(lens);
  }
  return bid;
}

uint64_t dsv41_nvme_submit_batch(dsv41_nvme_t *ctx, const uint64_t *slot_indices,
                                 void *const *dst_ptrs, int count) {
  return dsv41_nvme_submit_batch_prio(ctx, slot_indices, dst_ptrs, count, 0);
}

int dsv41_nvme_cancel_batch(dsv41_nvme_t *ctx, uint64_t batch_id) {
  if (!ctx || batch_id == 0) return -EINVAL;
  batch_slot_t *b = &ctx->batches[batch_id & DSV41_BATCH_MASK];
  if (atomic_load_explicit(&b->batch_id, memory_order_acquire) != batch_id) {
    return 0;
  }
  if (atomic_load_explicit(&b->state, memory_order_acquire) == BATCH_INFLIGHT) {
    atomic_store_explicit(&b->cancelled, 1, memory_order_release);
    return 1;
  }
  return 0;
}

int dsv41_nvme_poll_batch(dsv41_nvme_t *ctx, uint64_t batch_id) {
  if (!ctx || batch_id == 0) return -EINVAL;

  batch_slot_t *b = &ctx->batches[batch_id & DSV41_BATCH_MASK];
  if (atomic_load_explicit(&b->batch_id, memory_order_acquire) != batch_id) {
    return -EINVAL;
  }

  uint32_t st = atomic_load_explicit(&b->state, memory_order_acquire);
  if (st == BATCH_FREE) return -EINVAL;

  if (st == BATCH_INFLIGHT && ctx->backend == BACKEND_IO_URING) {
    (void)uring_drain_cqes(ctx);
    st = atomic_load_explicit(&b->state, memory_order_acquire);
  }

  if (st == BATCH_DONE) {
    int32_t err = atomic_load_explicit(&b->error, memory_order_acquire);
    return (err != 0) ? (int)err : 1;
  }
  return 0;
}

int dsv41_nvme_wait_batch(dsv41_nvme_t *ctx, uint64_t batch_id) {
  if (!ctx || batch_id == 0) return -EINVAL;

  batch_slot_t *b = &ctx->batches[batch_id & DSV41_BATCH_MASK];
  if (atomic_load_explicit(&b->batch_id, memory_order_acquire) != batch_id) {
    return -EINVAL;
  }

  uint32_t st = atomic_load_explicit(&b->state, memory_order_acquire);
  if (st == BATCH_FREE) return -EINVAL;

  if (ctx->backend == BACKEND_IO_URING) {
    while (atomic_load_explicit(&b->state, memory_order_acquire) == BATCH_INFLIGHT) {
      if (uring_drain_cqes(ctx) > 0) continue;
      if (atomic_load_explicit(&b->state, memory_order_acquire) != BATCH_INFLIGHT) break;
      int r = sys_io_uring_enter(ctx->ring_fd, 0, 1, IORING_ENTER_GETEVENTS);
      if (r < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) {
        int err = -errno;
        atomic_store_explicit(&b->state, BATCH_FREE, memory_order_release);
        return err;
      }
      (void)uring_drain_cqes(ctx);
    }
  } else {
    int wsp = ctx->wait_spin_iters;
    for (int s = 0; s < wsp; s++) {
      if (atomic_load_explicit(&b->state, memory_order_acquire) != BATCH_INFLIGHT) {
        goto wait_done;
      }
      cpu_relax();
    }
    atomic_fetch_add_explicit(&b->waiters, 1, memory_order_seq_cst);
    while (atomic_load_explicit(&b->state, memory_order_acquire) == BATCH_INFLIGHT) {
      futex_wait_u32(&b->state, BATCH_INFLIGHT);
    }
    atomic_fetch_sub_explicit(&b->waiters, 1, memory_order_relaxed);
  }
wait_done:

  int32_t err = atomic_load_explicit(&b->error, memory_order_acquire);
  atomic_store_explicit(&b->state, BATCH_FREE, memory_order_release);
  return (int)err;
}
