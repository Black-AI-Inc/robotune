// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
// Kept in its own translation unit: <asm/termbits.h> (termios2) clashes with <termios.h>.
#include <asm/termbits.h>
#include <asm/ioctls.h>

extern "C" int ioctl(int fd, unsigned long request, ...);

namespace robotune::detail {

int set_custom_baud(int fd, int baud) {
    struct termios2 t2;
    if (ioctl(fd, TCGETS2, &t2) != 0) return -1;
    t2.c_cflag &= ~CBAUD;
    t2.c_cflag |= BOTHER;
    t2.c_ispeed = static_cast<speed_t>(baud);
    t2.c_ospeed = static_cast<speed_t>(baud);
    if (ioctl(fd, TCSETS2, &t2) != 0) return -1;
    return 0;
}

}  // namespace robotune::detail
