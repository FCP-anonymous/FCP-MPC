import threading
import time


class SensorStream:
    """
    Thread-safe single-slot buffer for a sensor data stream.

    Callbacks write with put(); the main loop reads with get() or the
    .data property.  Every write records a wall-clock timestamp and an
    incrementing sequence number so consumers can detect staleness and
    tell whether new data has arrived.
    """
    __slots__ = ('_lock', '_data', '_stamp', '_seq')

    def __init__(self):
        self._lock = threading.Lock()
        self._data = None
        self._stamp = None
        self._seq = 0

    def put(self, data, stamp=None):
        with self._lock:
            self._data = data
            self._stamp = stamp if stamp is not None else time.time()
            self._seq += 1

    def get(self):
        with self._lock:
            return self._data, self._stamp, self._seq

    @property
    def data(self):
        with self._lock:
            return self._data

    @property
    def stamp(self):
        with self._lock:
            return self._stamp

    def is_fresh(self, max_age_sec):
        with self._lock:
            if self._stamp is None:
                return False
            return (time.time() - self._stamp) < max_age_sec
