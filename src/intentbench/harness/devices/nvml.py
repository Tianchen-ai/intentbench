"""Read-only snapshots at the boundaries of paired CUDA measurements."""
from contextlib import contextmanager
import ctypes as ct
import time


def _bind(lib, name, *types):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = types, ct.c_int
    return fn


@contextmanager
def clock_reader(device):
    """Resolve the actual CUDA device once, even with visible-device remapping."""
    import torch

    uuid = str(torch.cuda.get_device_properties(device).uuid).encode("ascii")
    library = ct.CDLL("libnvidia-ml.so.1")
    handle = ct.c_void_p()
    init = _bind(library, "nvmlInit_v2")
    stop = _bind(library, "nvmlShutdown")
    lookup = _bind(library, "nvmlDeviceGetHandleByUUID", ct.c_char_p, ct.POINTER(ct.c_void_p))
    if init():
        raise RuntimeError("could not initialize NVML for CUDA clock observations")
    try:
        if lookup(uuid, ct.byref(handle)):
            raise RuntimeError("NVML could not resolve the CUDA device UUID")
        clock = _bind(library, "nvmlDeviceGetClockInfo", ct.c_void_p, ct.c_uint, ct.POINTER(ct.c_uint))
        power = _bind(library, "nvmlDeviceGetPowerUsage", ct.c_void_p, ct.POINTER(ct.c_uint))
        events = _bind(library, "nvmlDeviceGetCurrentClocksEventReasons", ct.c_void_p,
                       ct.POINTER(ct.c_ulonglong))
        start = time.monotonic_ns()

        def read():
            mhz, mw, bits = ct.c_uint(), ct.c_uint(), ct.c_ulonglong()
            values = {"elapsed_ns": time.monotonic_ns() - start}
            if clock(handle, 1, ct.byref(mhz)):  # NVML_CLOCK_SM
                raise RuntimeError("NVML could not read the SM clock")
            values["sm_mhz"] = mhz.value
            if not power(handle, ct.byref(mw)):
                values["power_mw"] = mw.value
            if not events(handle, ct.byref(bits)):
                values["clock_event_bits"] = bits.value
                values["power_capped"] = bool(bits.value & 4)
            return values

        yield read
    finally:
        stop()
