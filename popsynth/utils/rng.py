import numpy as np


class RNGMixin:
    """Gives a component a numpy Generator. A population sets it before drawing; standalone use gets a fresh unseeded one."""

    @property
    def rng(self) -> np.random.Generator:
        if getattr(self, "_rng", None) is None:
            self._rng = np.random.default_rng()
        return self._rng

    def set_rng(self, rng: np.random.Generator) -> None:
        self._rng = rng
