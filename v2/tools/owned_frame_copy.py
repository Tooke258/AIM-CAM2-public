"""Checked fixed-layout memcpy alternative, retaining owners of all addresses."""
import ctypes
import numpy as np


class OwnedFrameCopy:
    def __init__(self, sources, destinations):
        self.sources = tuple(sources)
        self.destinations = destinations
        if (not self.sources or destinations.dtype != np.uint8 or destinations.ndim != 4
                or destinations.shape[0] != 2 or destinations.shape[-1] != 3
                or not destinations.flags.c_contiguous or not destinations.flags.writeable):
            raise ValueError('Two writable contiguous uint8 BGR destination slots required')
        shape = destinations.shape[1:]
        if any(s.dtype != np.uint8 or s.shape != shape or not s.flags.c_contiguous for s in self.sources):
            raise ValueError('Sources must retain the same contiguous uint8 BGR layout')
        self.bytes = destinations[0].nbytes
        if self.bytes < 1:
            raise ValueError('Empty frames are not supported')
        self.source_addresses = tuple(s.ctypes.data for s in self.sources)
        self.destination_addresses = tuple(destinations[s].ctypes.data for s in range(2))

    def copy(self, index, slot):
        if not 0 <= index < len(self.sources) or slot not in (0, 1):
            raise IndexError('Invalid source index or destination slot')
        # Owners remain strongly referenced. Caller owns the destination lease
        # and may not resize/rebind source storage while this copier is in use.
        ctypes.memmove(self.destination_addresses[slot], self.source_addresses[index], self.bytes)
