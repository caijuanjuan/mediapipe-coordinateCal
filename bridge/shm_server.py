"""
Shared-memory hand-detection service.

Run this as a standalone process (the C++/Qt app launches it, e.g. via
QProcess, or you start it manually). It creates the POSIX shared-memory
segments and named semaphores, then loops forever:

    wait for a frame  →  detect + recognize gesture  →  write JSON result  →  signal

The C++ client (cpp/hand_client.cpp) drives it one frame at a time.

Usage:
    python -m bridge.shm_server                       # default: mediapipe / gpu
    python -m bridge.shm_server --model rtmpose --device cpu

Dependencies: posix_ipc  (pip install posix-ipc)
"""

import argparse
import json
import mmap
import signal
import struct
import sys

import numpy as np
import posix_ipc

from . import protocol as P
from .hand_session import HandSession


class _Service:
    def __init__(self, model_type: str, device: str):
        self.session = HandSession(model_type, device)
        self._running = True

        # Reset any stale objects left behind by a previous crashed run, so we
        # always start from a known state (semaphores back to 0).
        self._unlink_existing()

        # Create fresh shared memory + semaphores. The service owns their
        # lifecycle and unlinks them on exit; the C++ client only opens them.
        self._frame_shm = posix_ipc.SharedMemory(
            P.FRAME_SHM_NAME, posix_ipc.O_CREAT, size=P.FRAME_SHM_SIZE)
        self._frame_map = mmap.mmap(self._frame_shm.fd, P.FRAME_SHM_SIZE)
        self._frame_shm.close_fd()

        self._result_shm = posix_ipc.SharedMemory(
            P.RESULT_SHM_NAME, posix_ipc.O_CREAT, size=P.RESULT_SHM_SIZE)
        self._result_map = mmap.mmap(self._result_shm.fd, P.RESULT_SHM_SIZE)
        self._result_shm.close_fd()

        self._sem_frame = posix_ipc.Semaphore(
            P.SEM_FRAME_READY, posix_ipc.O_CREAT, initial_value=0)
        self._sem_result = posix_ipc.Semaphore(
            P.SEM_RESULT_READY, posix_ipc.O_CREAT, initial_value=0)

        print(f"[Service] Ready — model={self.session.model_name}", flush=True)
        print(f"[Service] frame shm={P.FRAME_SHM_NAME} ({P.FRAME_SHM_SIZE} B), "
              f"result shm={P.RESULT_SHM_NAME}", flush=True)

    @staticmethod
    def _unlink_existing():
        for unlink, name in (
            (posix_ipc.unlink_shared_memory, P.FRAME_SHM_NAME),
            (posix_ipc.unlink_shared_memory, P.RESULT_SHM_NAME),
            (posix_ipc.unlink_semaphore, P.SEM_FRAME_READY),
            (posix_ipc.unlink_semaphore, P.SEM_RESULT_READY),
        ):
            try:
                unlink(name)
            except posix_ipc.ExistentialError:
                pass

    def stop(self, *_):
        self._running = False
        # Wake the blocking acquire() so the loop can exit.
        try:
            self._sem_frame.release()
        except Exception:
            pass

    def run(self):
        while self._running:
            self._sem_frame.acquire()
            if not self._running:
                break

            magic, frame_id, w, h, c = P.unpack_frame_header(self._frame_map)
            if magic != P.MAGIC:
                print(f"[Service] bad magic {magic:#x}; skipping frame", flush=True)
                self._write_result({"fps": 0.0, "model": self.session.model_name,
                                    "hands": [], "frame_id": frame_id})
                self._sem_result.release()
                continue

            nbytes = w * h * c
            frame = np.frombuffer(
                self._frame_map, dtype=np.uint8, count=nbytes, offset=P.FRAME_DATA_OFFSET
            ).reshape(h, w, c)

            try:
                result = self.session.process(frame)
            except Exception as e:  # never let one bad frame kill the service
                print(f"[Service] process error: {e}", flush=True)
                result = {"fps": 0.0, "model": self.session.model_name, "hands": []}

            result["frame_id"] = int(frame_id)
            self._write_result(result)
            self._sem_result.release()

    def _write_result(self, result: dict):
        payload = json.dumps(result, ensure_ascii=False).encode("utf-8")
        if P.RESULT_DATA_OFFSET + len(payload) > P.RESULT_SHM_SIZE:
            payload = json.dumps(
                {"fps": result.get("fps", 0.0), "model": result.get("model", ""),
                 "hands": [], "frame_id": result.get("frame_id", 0)}
            ).encode("utf-8")
        self._result_map[0:P.RESULT_DATA_OFFSET] = struct.pack(P.RESULT_LEN_FMT, len(payload))
        self._result_map[P.RESULT_DATA_OFFSET:P.RESULT_DATA_OFFSET + len(payload)] = payload

    def close(self):
        print("[Service] Shutting down…", flush=True)
        try:
            self.session.close()
        except Exception:
            pass
        for m in (self._frame_map, self._result_map):
            try:
                m.close()
            except Exception:
                pass
        for sem in (self._sem_frame, self._sem_result):
            try:
                sem.close()
            except Exception:
                pass
        self._unlink_existing()


def main():
    ap = argparse.ArgumentParser(description="Shared-memory hand-detection service")
    ap.add_argument("--model", default="mediapipe", choices=["mediapipe", "rtmpose"])
    ap.add_argument("--device", default="gpu", choices=["cpu", "gpu", "cuda"])
    args = ap.parse_args()

    svc = _Service(args.model, args.device)
    signal.signal(signal.SIGINT, svc.stop)
    signal.signal(signal.SIGTERM, svc.stop)
    try:
        svc.run()
    finally:
        svc.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
