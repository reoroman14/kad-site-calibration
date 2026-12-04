# Resource monitoring helpers (aggregates only).
import os

import psutil


class RamSampler:
    # # peak resident memory of this process and its DataLoader worker processes (sampled on demand)
    def __init__(self):
        self.proc = psutil.Process(os.getpid())
        self.peak_total = 0

    def sample(self):
        total = self.proc.memory_info().rss
        for ch in self.proc.children(recursive=True):
            try:
                total += ch.memory_info().rss
            except psutil.Error:
                pass
        self.peak_total = max(self.peak_total, total)

    def main_peak(self):
        mi = self.proc.memory_info()
        return getattr(mi, "peak_wset", mi.rss)
