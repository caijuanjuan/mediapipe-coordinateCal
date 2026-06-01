"""
Smoke test: mimic the C++ client over the shared-memory protocol entirely in
Python, to validate bridge/protocol.py + bridge/shm_server.py end to end without
needing the compiled C++ binary.

    python -m bridge._smoke_test
"""
import json
import mmap
import struct
import time

import numpy as np
import posix_ipc

from . import protocol as P


def main():
    # Open the objects the service created.
    fshm = posix_ipc.SharedMemory(P.FRAME_SHM_NAME)
    fmap = mmap.mmap(fshm.fd, P.FRAME_SHM_SIZE)
    fshm.close_fd()
    rshm = posix_ipc.SharedMemory(P.RESULT_SHM_NAME)
    rmap = mmap.mmap(rshm.fd, P.RESULT_SHM_SIZE)
    rshm.close_fd()
    sem_frame = posix_ipc.Semaphore(P.SEM_FRAME_READY)
    sem_result = posix_ipc.Semaphore(P.SEM_RESULT_READY)

    w, h, c = 640, 480, 3
    rng = np.random.default_rng(0)

    for i in range(5):
        frame = rng.integers(0, 255, size=(h, w, c), dtype=np.uint8)

        fmap[0:struct.calcsize(P.FRAME_HEADER_FMT)] = P.pack_frame_header(i, w, h, c)
        nbytes = w * h * c
        fmap[P.FRAME_DATA_OFFSET:P.FRAME_DATA_OFFSET + nbytes] = frame.tobytes()

        t0 = time.perf_counter()
        sem_frame.release()
        sem_result.acquire()
        rtt = (time.perf_counter() - t0) * 1000

        (length,) = struct.unpack_from(P.RESULT_LEN_FMT, rmap, 0)
        payload = bytes(rmap[P.RESULT_DATA_OFFSET:P.RESULT_DATA_OFFSET + length])
        result = json.loads(payload.decode("utf-8"))
        print(f"frame {i}: rtt={rtt:6.1f} ms  hands={len(result['hands'])}  "
              f"fps={result['fps']}  model={result['model']}  frame_id={result.get('frame_id')}")

    print("OK — protocol round-trip works.")
    fmap.close()
    rmap.close()
    sem_frame.close()
    sem_result.close()


if __name__ == "__main__":
    main()
