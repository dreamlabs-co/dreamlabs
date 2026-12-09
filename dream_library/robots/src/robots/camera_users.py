"""Which other programs have a camera open, so setup can name them instead of reporting a camera that sends nothing.

On Linux a camera is a `/dev/video*` node, and a program holding it open has a file descriptor that links to it under
`/proc/<pid>/fd`. users() walks those links and answers each program with the node it holds, its name
(`/proc/<pid>/comm`) and its command line, leaving out this process (setup holds its own cameras open for the live
views). Only processes this user may read are seen: another user's program holding a camera is not named, and a
camera is never reported busy when it is not. Anywhere but Linux there is no `/proc` and users() answers nothing.

This only names the holder; whether a camera opens is still decided by opening it.
"""

import dataclasses
import os
import pathlib
from collections.abc import Iterable

## Where the kernel lists processes.
PROC = pathlib.Path("/proc")

## Where the camera nodes are.
DEV = pathlib.Path("/dev")

## Longest command line kept, characters; the rest is cut and marked with "...".
MAX_COMMAND_CHARS: int = 80


@dataclasses.dataclass(frozen=True)
class CameraUser:
    """One program holding one camera node open.

    Attributes:
    - device: The node it holds, e.g. `/dev/video2`.
    - pid: Its process id.
    - name: Its short name, e.g. `zoom` or `python3`.
    - command: Its command line, cut to #MAX_COMMAND_CHARS; empty when unreadable.
    """

    device: str
    pid: int
    name: str
    command: str


def nodes(dev: pathlib.Path = DEV) -> set[str]:
    """Every camera node there is, by its real path.

    @param dev Where the nodes are.
    @return The real paths of `/dev/video*`; empty when there are none.
    """
    return {os.path.realpath(path) for path in dev.glob("video*")}


def node_of(value: str, dev: pathlib.Path = DEV) -> str | None:
    """The node a camera entry's value opens: an index is `/dev/video<index>`, a path (by-id, by-path) its target.

    @param value A camera entry's `value` for the `device` source.
    @param dev Where the nodes are.
    @return The node's real path, or None when the value names no node.
    """
    path = dev / f"video{value}" if value.isdigit() else pathlib.Path(value)
    return os.path.realpath(path) if path.exists() else None


def users(
    devices: Iterable[str] | None = None, proc: pathlib.Path = PROC, own_pid: int | None = None
) -> list[CameraUser]:
    """The other programs holding a camera node open.

    @param devices The real paths of the nodes to look for; every camera node (nodes()) when None.
    @param proc Where the processes are listed.
    @param own_pid A process to leave out; this process when None.
    @return One #CameraUser per program and node, by node then pid; empty when none, or without `/proc`.
    """
    wanted = set(nodes() if devices is None else devices)
    skip = os.getpid() if own_pid is None else own_pid
    if not wanted or not proc.is_dir():
        return []
    found: set[tuple[str, int]] = set()
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == skip:
            continue
        try:
            links = list((entry / "fd").iterdir())
        except OSError:  # another user's process, or one that just ended
            continue
        for link in links:
            try:
                target = os.readlink(link)
            except OSError:
                continue
            if target in wanted:
                found.add((target, int(entry.name)))
    return [_user(device, pid, proc) for device, pid in sorted(found)]


def describe(found: list[CameraUser]) -> str:
    """The programs in words, one clause each: `zoom (pid 1234) has /dev/video2 open`.

    @param found What users() answered.
    @return The clauses joined by `; `, or an empty string for none.
    """
    return "; ".join(f"{user.name} (pid {user.pid}) has {user.device} open" for user in found)


def _user(device: str, pid: int, proc: pathlib.Path) -> CameraUser:
    """One #CameraUser, its name and command read from `/proc`; a process that ended meanwhile reads as `pid <n>`."""
    try:
        name = (proc / str(pid) / "comm").read_text().strip()
    except OSError:
        name = f"pid {pid}"
    try:
        command = (proc / str(pid) / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        command = ""
    if len(command) > MAX_COMMAND_CHARS:
        command = command[: MAX_COMMAND_CHARS - 3] + "..."
    return CameraUser(device=device, pid=pid, name=name or f"pid {pid}", command=command)
