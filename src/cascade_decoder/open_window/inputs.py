"""Visible-only tensor inputs for the archived surface Z memory architecture."""

from math import log
import numpy as np


class SurfaceWindow:
    def __init__(self, coordinates, visible, hidden, *, distance, rounds, p):
        self.distance, self.rounds, self.p = distance, rounds, p
        self.visible = self._coordinates(coordinates, visible)
        self.hidden = self._coordinates(coordinates, hidden)
        if (len(hidden) != (distance ** 2 - 1) // 2
                or np.any(self.hidden[:, 2] != rounds)
                or np.any(self.visible[:, 2] < 0) or np.any(self.visible[:, 2] >= rounds)):
            raise ValueError("checkpoint requires the full archived surface endpoint observation")
        self.hidden_coords = self.hidden[:, [1, 0]]
        sites = {tuple(yx) for yx in self.hidden_coords}
        self.offset = np.array([0 if (y, x) in sites else 2 for x, y, _ in self.visible])

    def _coordinates(self, coordinates, ids):
        values = np.array([coordinates[i][:3] for i in ids])
        if (values.shape != (len(ids), 3) or not np.all(values == values.astype(int))
                or np.any(values[:, :2] % 2)
                or np.any((values[:, :2] < 0) | (values[:, :2] > 2 * self.distance))):
            raise ValueError("checkpoint requires integer coordinates on the rotated surface grid")
        result = values.astype(int)
        result[:, :2] //= 2
        return result

    def tokens(self, visible):
        bits = np.asarray(visible)
        if bits.ndim != 2 or bits.shape[1] != len(self.visible) or np.any((bits != 0) & (bits != 1)):
            raise ValueError("checkpoint accepts only the declared visible detector columns")
        data = np.full((len(bits), self.rounds + 1, self.distance + 1, self.distance + 1), 4, dtype=np.int64)
        x, y, t = self.visible.T
        data[:, t, y, x] = bits + self.offset
        x, y, t = self.hidden.T
        data[:, t, y, x] = 5
        return data

    def context(self, count, *, virtual_gap=None, root_weight=None, virtual_hidden=None):
        if not 0 < self.p < 1:
            raise ValueError("probability context requires 0 < p < 1")
        context = np.tile(np.array([log(self.p / (1 - self.p)), self.rounds / self.distance],
                                   dtype=np.float32), (count, 1))
        if virtual_gap is None:
            return context
        hidden = np.asarray(virtual_hidden)
        if (hidden.shape != (count, len(self.hidden)) or np.any((hidden != 0) & (hidden != 1))
                or np.shape(virtual_gap) != (count,) or np.shape(root_weight) != (count,)):
            raise ValueError("virtual completion features have incorrect shape or parity")
        return np.column_stack([context, np.asarray(virtual_gap) / 10, np.asarray(root_weight) / 50,
                                hidden.mean(axis=1), hidden]).astype(np.float32)
