"""Reserve the loopback port before model loading. A private pipe controls owned services."""

import errno
import os
import socket
import sys
from threading import Thread


PORT_BUSY = 98


def bind(sock, port):
    if os.name != "nt":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))


def port_free(port):
    with socket.socket() as sock:
        try:
            bind(sock, port)
        except OSError as exc:
            if exc.errno in (errno.EADDRINUSE, errno.EACCES):
                return False
            raise
    return True


def watch_parent(server, fd):
    # EOF also arrives if the parent process dies without calling close().
    try:
        os.read(fd, 1)
    finally:
        server.should_exit = True


def serve(app, port, managed):
    import uvicorn

    with socket.socket() as sock:
        try:
            bind(sock, port)
            # On Windows let asyncio listen only after model startup. Otherwise
            # stale probes can fill the accept queue before Proactor starts.
            if os.name != "nt":
                sock.listen()
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE and managed:
                raise SystemExit(PORT_BUSY) from exc
            raise SystemExit(f"无法监听 127.0.0.1:{port}，{exc}") from exc

        config = uvicorn.Config(app, host="127.0.0.1", port=port, ws_max_size=131072,
                                access_log=not managed)
        server = uvicorn.Server(config)
        if managed:
            Thread(target=watch_parent, args=(server, sys.stdin.fileno()), daemon=True).start()
        server.run(sockets=[sock])
