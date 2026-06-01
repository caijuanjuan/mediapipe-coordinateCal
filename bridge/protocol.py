"""
Shared-memory IPC protocol — single source of truth for the layout shared
between the Python service and the C++/Qt client.

Any change here MUST be mirrored in cpp/hand_protocol.h.

────────────────────────────────────────────────────────────────────────────
Handshake (lock-step request/response, one frame in flight):

    C++ (producer)                         Python (consumer)
    ───────────────                        ─────────────────
    write frame → frame_shm
    sem_post(SEM_FRAME_READY)  ─────────▶  sem_wait(SEM_FRAME_READY)
    sem_wait(SEM_RESULT_READY)             read frame, detect + gesture
                                           write JSON → result_shm
                               ◀─────────  sem_post(SEM_RESULT_READY)
    read result ← result_shm

Frame shared memory layout:
    offset 0    : uint32  magic      (MAGIC)
    offset 4    : uint32  frame_id   (monotonic, set by C++)
    offset 8    : int32   width      (pixels)
    offset 12   : int32   height     (pixels)
    offset 16   : int32   channels   (always 3, BGR)
    offset 64   : raw BGR bytes, height * width * channels

Result shared memory layout:
    offset 0    : uint32  payload_len (UTF-8 JSON byte length)
    offset 4    : JSON payload (see HandSession.process for schema)
────────────────────────────────────────────────────────────────────────────
"""

import struct
import sys

# ── Object names ───────────────────────────────────────────────────────────
# POSIX requires a leading '/'; Windows kernel object names must NOT have one.
# The C++ side picks the same spelling via #ifdef _WIN32 in hand_protocol.h.
_WIN = sys.platform == "win32"
FRAME_SHM_NAME = "hand_frame" if _WIN else "/hand_frame"
RESULT_SHM_NAME = "hand_result" if _WIN else "/hand_result"
SEM_FRAME_READY = "hand_frame_ready" if _WIN else "/hand_frame_ready"
SEM_RESULT_READY = "hand_result_ready" if _WIN else "/hand_result_ready"

# ── Magic + header ─────────────────────────────────────────────────────────
MAGIC = 0x444E4148  # 'HAND' little-endian
FRAME_HEADER_FMT = "<IIiii"  # magic, frame_id, width, height, channels
FRAME_DATA_OFFSET = 64       # raw pixels start here (header is 20 bytes, padded)

# ── Capacity ───────────────────────────────────────────────────────────────
MAX_WIDTH = 1920
MAX_HEIGHT = 1080
CHANNELS = 3
FRAME_SHM_SIZE = FRAME_DATA_OFFSET + MAX_WIDTH * MAX_HEIGHT * CHANNELS
RESULT_SHM_SIZE = 256 * 1024  # 256 KB — JSON result is only a few hundred bytes

RESULT_LEN_FMT = "<I"  # uint32 payload length prefix
RESULT_DATA_OFFSET = 4


def pack_frame_header(frame_id: int, width: int, height: int, channels: int) -> bytes:
    return struct.pack(FRAME_HEADER_FMT, MAGIC, frame_id, width, height, channels)


def unpack_frame_header(buf) -> tuple:
    """Return (magic, frame_id, width, height, channels) from a buffer/mmap."""
    return struct.unpack_from(FRAME_HEADER_FMT, buf, 0)
