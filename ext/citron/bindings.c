#include "bindings.h"
#include "weights.h"
#include <ruby/thread.h>
#include <string.h>
#include <errno.h>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif

typedef struct {
    VALUE owner;
    void *address;
    size_t size, offset;
    int view, mapped_file;
    const int *busy;
} Buffer;

static VALUE buffer_class;

static void release(Buffer *b) {
    if (b->address && b->mapped_file) citron_unmap_weights(b->address, b->size);
    b->address = NULL;
}

static void mark_buffer(void *ptr) { rb_gc_mark(((Buffer *)ptr)->owner); }
static void free_buffer(void *ptr) { release(ptr); xfree(ptr); }

static const rb_data_type_t buffer_type = {
    "Citron::Buffer", {mark_buffer, free_buffer}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY
};

static Buffer *get_buffer(VALUE value) {
    Buffer *b;
    TypedData_Get_Struct(value, Buffer, &buffer_type, b);
    return b;
}

VALUE citron_buffer(void *address, size_t size, VALUE owner, int mapped_file) {
    Buffer *b;
    VALUE result = TypedData_Make_Struct(buffer_class, Buffer, &buffer_type, b);
    *b = (Buffer){.address = address, .size = size, .owner = owner, .mapped_file = mapped_file};
    return result;
}

void citron_buffer_guard(VALUE value, const int *busy) {
    get_buffer(value)->busy = busy;
}

void citron_buffer_close(VALUE value) {
    Buffer *b = get_buffer(value);
    if (b->view) rb_raise(rb_eArgError, "expected a whole mapping");
    release(b);
}

static void check_range(size_t capacity, size_t offset, size_t size) {
    if (offset > capacity || size > capacity - offset)
        rb_raise(rb_eRangeError, "access outside buffer");
}

static void *address(VALUE value, size_t offset, size_t size, int write) {
    Buffer *b = get_buffer(value);
    check_range(b->size, offset, size);
    Buffer *root = b->view ? get_buffer(b->owner) : b;
    if (!root->address) rb_raise(rb_eIOError, "buffer is closed");
    if (root->busy && *root->busy) rb_raise(rb_eIOError, "Vulkan context busy");
    if (write && root->mapped_file) rb_raise(rb_eIOError, "model mapping is read-only");
    return (char *)root->address + b->offset + offset;
}

const void *citron_buffer_input(VALUE value, size_t size) {
    if (RB_TYPE_P(value, T_STRING)) {
        check_range(RSTRING_LEN(value), 0, size);
        return RSTRING_PTR(value);
    }
    return address(value, 0, size, 0);
}

void *citron_buffer_output(VALUE value, size_t size) {
    if (RB_TYPE_P(value, T_STRING)) {
        check_range(RSTRING_LEN(value), 0, size);
        rb_str_modify(value);
        return RSTRING_PTR(value);
    }
    return address(value, 0, size, 1);
}

VALUE citron_buffer_slice(VALUE self, size_t offset, size_t length) {
    Buffer *b = get_buffer(self);
    check_range(b->size, offset, length);
    Buffer *view;
    VALUE result = TypedData_Make_Struct(buffer_class, Buffer, &buffer_type, view);
    *view = (Buffer){.owner = b->view ? b->owner : self, .view = 1,
                     .offset = b->offset + offset, .size = length};
    return result;
}

static VALUE buffer_add(VALUE self, VALUE delta) {
    size_t size = get_buffer(self)->size, offset = NUM2SIZET(delta);
    check_range(size, offset, 0);
    return citron_buffer_slice(self, offset, size - offset);
}

static VALUE buffer_read(VALUE self, VALUE offset, VALUE length) {
    long n = NUM2LONG(length);
    if (n < 0) rb_raise(rb_eRangeError, "negative length");
    return rb_str_new(address(self, NUM2SIZET(offset), n, 0), n);
}

static VALUE buffer_write(VALUE self, VALUE offset, VALUE length, VALUE input) {
    size_t n = NUM2SIZET(length);
    const void *src = citron_buffer_input(input, n);
    memmove(address(self, NUM2SIZET(offset), n, 1), src, n);
    return input;
}

#ifdef _WIN32
// MinGW has no pread/pwrite and Ruby 4.0's headers no longer map them to rb_w32_pread: read and write at an
// offset through the file's handle, as pread/pwrite do (the file position is not used).
static int64_t citron_pio(int fd, char *p, size_t size, int64_t pos, int restore) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    OVERLAPPED at = {0};
    at.Offset = (DWORD)(uint64_t)pos;
    at.OffsetHigh = (DWORD)((uint64_t)pos >> 32);
    DWORD n = 0;
    BOOL ok = restore ? ReadFile(h, p, (DWORD)size, &n, &at) : WriteFile(h, p, (DWORD)size, &n, &at);
    if (!ok) {
        if (restore && GetLastError() == ERROR_HANDLE_EOF) return 0;
        errno = EIO;
        return -1;
    }
    return n;
}
#undef pread
#undef pwrite
#define pread(fd, p, size, pos) citron_pio(fd, (char *)(p), size, pos, 1)
#define pwrite(fd, p, size, pos) citron_pio(fd, (char *)(p), size, pos, 0)
#endif

// Both Metal's shared arena and Vulkan's mapped staging buffer are CPU accessible.
void citron_transfer_file(int fd, int64_t pos, char *p, size_t left, int restore) {
    if (pos < 0 || left > (size_t)(INT64_MAX - pos))
        rb_raise(rb_eRangeError, "invalid session file range");
    while (left) {
        size_t size = left < (8 << 20) ? left : (8 << 20);
        int64_t n = restore ? pread(fd, p, size, pos) : pwrite(fd, p, size, pos);
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0)
            rb_sys_fail("transferring session KV");
        if (!n)
            rb_raise(rb_eIOError, "short session KV transfer");
        pos += n;
        p += n;
        left -= n;
    }
}

/* This handle is owned by one transfer and cannot be closed/reused by Ruby
 * while the GVL is released. Windows synchronous handles update their cursor
 * even with an explicit OVERLAPPED offset, so do not simply duplicate one. */
intptr_t citron_open_transfer_file(int fd, int restore) {
#ifdef _WIN32
    HANDLE source = (HANDLE)_get_osfhandle(fd);
    if (source == INVALID_HANDLE_VALUE) return -1;
    HANDLE h = ReOpenFile(source, restore ? GENERIC_READ : GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_OVERLAPPED);
    return (intptr_t)h; /* -1: caller retains the original GVL-held path */
#else
    return dup(fd);
#endif
}

void citron_close_transfer_file(intptr_t file) {
#ifdef _WIN32
    CloseHandle((HANDLE)file);
#else
    close((int)file);
#endif
}

typedef struct {
    intptr_t file;
    int64_t pos;
    char *p;
    size_t left;
    int restore, error;
} FileTransfer;

static int64_t positioned(FileTransfer *t, size_t size) {
#ifdef _WIN32
    HANDLE h = (HANDLE)t->file;
    OVERLAPPED at = {0};
    at.Offset = (DWORD)(uint64_t)t->pos;
    at.OffsetHigh = (DWORD)((uint64_t)t->pos >> 32);
    DWORD n = 0;
    BOOL ok = t->restore ? ReadFile(h, t->p, (DWORD)size, &n, &at)
                         : WriteFile(h, t->p, (DWORD)size, &n, &at);
    if (!ok) {
        DWORD code = GetLastError();
        if (code == ERROR_IO_PENDING) {
            /* Only one operation is ever outstanding on this private handle. */
            if (GetOverlappedResult(h, &at, &n, TRUE)) return n;
            code = GetLastError();
        }
        if (t->restore && code == ERROR_HANDLE_EOF) return 0;
        errno = EIO;
        return -1;
    }
    return n;
#else
    return t->restore ? pread((int)t->file, t->p, size, t->pos)
                      : pwrite((int)t->file, t->p, size, t->pos);
#endif
}

static void *transfer_without_gvl(void *arg) {
    FileTransfer *t = arg;
    while (t->left) {
        size_t size = t->left < (8 << 20) ? t->left : (8 << 20);
        int64_t n = positioned(t, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (n < 0) t->error = errno;
            break;
        }
        t->pos += n;
        t->p += n;
        t->left -= n;
    }
    return NULL;
}

void citron_transfer_file_unlocked(intptr_t file, int64_t pos, char *p, size_t left, int restore) {
    if (pos < 0 || left > (size_t)(INT64_MAX - pos))
        rb_raise(rb_eRangeError, "invalid session file range");
    FileTransfer transfer = {file, pos, p, left, restore, 0};
    /* No async unblocking callback: the staging range must remain owned until
     * the kernel has completely finished the bounded I/O, even on Ruby unwind. */
    rb_thread_call_without_gvl(transfer_without_gvl, &transfer, NULL, NULL);
    if (transfer.error) rb_syserr_fail(transfer.error, "transferring session KV");
    if (transfer.left) rb_raise(rb_eIOError, "short session KV transfer");
}

void Init_citron_native(void) {
    VALUE citron = rb_define_module("Citron");
    buffer_class = rb_define_class_under(citron, "Buffer", rb_cObject);
    rb_undef_alloc_func(buffer_class);
    rb_define_method(buffer_class, "+", buffer_add, 1);
    rb_define_method(buffer_class, "[]", buffer_read, 2);
    rb_define_method(buffer_class, "[]=", buffer_write, 3);
    citron_init_compute(citron);
    citron_init_weights(citron);
    citron_init_vocab(citron);
    citron_init_vision(citron);
}
