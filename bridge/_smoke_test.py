"""
Smoke test: mimic the C++ client over the shared-memory protocol entirely in
Python, to validate bridge/protocol.py + bridge/shm_server.py end to end without
needing the compiled C++ binary. Works on Linux and Windows.

    python -m bridge._smoke_test
"""
import json
import struct
import time

import numpy as np

from . import ipc
from . import protocol as P


def main():
    # Attach to the objects the service created.
    frame = ipc.SharedMem(P.FRAME_SHM_NAME, P.FRAME_SHM_SIZE, create=False)
    result = ipc.SharedMem(P.RESULT_SHM_NAME, P.RESULT_SHM_SIZE, create=False)
    sem_frame = ipc.NamedSemaphore(P.SEM_FRAME_READY, create=False)
    sem_result = ipc.NamedSemaphore(P.SEM_RESULT_READY, create=False)

    fbuf, rbuf = frame.buf, result.buf
    w, h, c = 640, 480, 3
    hdr = struct.calcsize(P.FRAME_HEADER_FMT)
    rng = np.random.default_rng(0)

    for i in range(5):
        img = rng.integers(0, 255, size=(h, w, c), dtype=np.uint8)
        fbuf[0:hdr] = P.pack_frame_header(i, w, h, c)
        nbytes = w * h * c
        fbuf[P.FRAME_DATA_OFFSET:P.FRAME_DATA_OFFSET + nbytes] = img.tobytes()

        t0 = time.perf_counter()
        sem_frame.release()
        sem_result.acquire()
        rtt = (time.perf_counter() - t0) * 1000

        (length,) = struct.unpack_from(P.RESULT_LEN_FMT, rbuf, 0)
        payload = bytes(rbuf[P.RESULT_DATA_OFFSET:P.RESULT_DATA_OFFSET + length])
        res = json.loads(payload.decode("utf-8"))
        print(f"frame {i}: rtt={rtt:6.1f} ms  hands={len(res['hands'])}  "
              f"fps={res['fps']}  model={res['model']}  frame_id={res.get('frame_id')}")

    print("OK — protocol round-trip works.")
    for obj in (frame, result, sem_frame, sem_result):
        obj.close()


if __name__ == "__main__":
    main()
