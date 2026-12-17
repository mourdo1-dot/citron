#include <stdint.h>
#include <stdio.h>
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
int main(void) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);  /* binary tables: no CRLF translation */
#endif
    return fwrite(iq2xxs_grid, sizeof(iq2xxs_grid), 1, stdout) != 1 ||
           fwrite(iq3s_grid, sizeof(iq3s_grid), 1, stdout) != 1 ||
           fwrite(iq3xxs_grid, sizeof(iq3xxs_grid), 1, stdout) != 1 ||
           fwrite(iq2s_grid, sizeof(iq2s_grid), 1, stdout) != 1 ||
           fwrite(iq2xs_grid, sizeof(iq2xs_grid), 1, stdout) != 1 ||
           fwrite(iq1s_grid, sizeof(iq1s_grid), 1, stdout) != 1 || fflush(stdout);
}
