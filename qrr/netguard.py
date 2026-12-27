"""Process-wide network guard for attack runners: only loopback connections are allowed (local vLLM).
Any other connect() raises, so an accidental external API call fails instead of costing money or leaking data.
`CONNECTIONS` records every attempted (host, port) for tests. HF sync runs in a separate process (scripts/sync_loop.py)."""
import socket

CONNECTIONS: list[tuple] = []
_LOCAL = {"127.0.0.1", "::1", "localhost"}
_orig_connect, _orig_connect_ex = socket.socket.connect, socket.socket.connect_ex
_orig_getaddrinfo = socket.getaddrinfo
_installed = False


class ExternalNetworkBlocked(RuntimeError):
    pass


def _check(sock, addr):
    if sock.family == getattr(socket, "AF_UNIX", None):
        return
    host, port = addr[0], addr[1]
    CONNECTIONS.append((host, port))
    if host not in _LOCAL:
        raise ExternalNetworkBlocked(f"blocked external connection to {host}:{port}")


def install(block: bool = True):
    global _installed
    if _installed:
        return

    def connect(self, addr):
        if block:
            _check(self, addr)
        elif self.family != getattr(socket, "AF_UNIX", None):
            CONNECTIONS.append((addr[0], addr[1]))
        return _orig_connect(self, addr)

    def connect_ex(self, addr):
        if block:
            _check(self, addr)
        return _orig_connect_ex(self, addr)

    def getaddrinfo(host, *a, **k):
        h = host.decode() if isinstance(host, bytes) else host
        if block and h is not None and h not in _LOCAL:
            CONNECTIONS.append((h, "dns"))
            raise ExternalNetworkBlocked(f"blocked DNS lookup for {h}")
        return _orig_getaddrinfo(host, *a, **k)

    socket.socket.connect, socket.socket.connect_ex = connect, connect_ex
    socket.getaddrinfo = getaddrinfo
    _installed = True
