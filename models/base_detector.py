from abc import ABC, abstractmethod
from typing import List
import numpy as np


class HandDetector(ABC):
    """
    Abstract base for hand keypoint detectors.

    detect() must return a list of dicts, one per detected hand:
        {
            'keypoints':  np.ndarray  shape (21, 2)  — pixel (x, y)
            'scores':     np.ndarray  shape (21,)    — confidence [0, 1]
            'handedness': str                        — 'Left' | 'Right' | 'Unknown'
        }
    """

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[dict]:
        pass

    @abstractmethod
    def close(self):
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass
