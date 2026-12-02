// Apply the selected Linux interface to IPv4 UDP sockets in this SDK process.
#define _GNU_SOURCE
#include <errno.h>
#include <net/if.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

int socket(int domain, int type, int protocol) {
    int fd = syscall(SYS_socket, domain, type, protocol);
    if (fd < 0 || domain != AF_INET ||
        (type & ~(SOCK_CLOEXEC | SOCK_NONBLOCK)) != SOCK_DGRAM ||
        (protocol != 0 && protocol != IPPROTO_UDP)) {
        return fd;
    }
    const char *device = getenv("T2_DDS_BIND_IFACE");
    if (!device || !*device || strlen(device) >= IFNAMSIZ) {
        close(fd);
        errno = EINVAL;
        return -1;
    }
    if (setsockopt(fd, SOL_SOCKET, SO_BINDTODEVICE, device, strlen(device) + 1) < 0) {
        int error = errno;
        perror("T2 DDS SO_BINDTODEVICE");
        close(fd);
        errno = error;
        return -1;
    }
    return fd;
}
