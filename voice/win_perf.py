"""
Keep a voice service at full speed when its window is in the background.

Windows 11 power throttling ("efficiency mode" / EcoQoS) slows down processes
whose window is not in focus, and on hybrid CPUs (e.g. i7-14700: 8 P-cores +
12 E-cores) it moves their threads to the efficiency cores. The Chatterbox
token loop then runs about 2x slower (slower than real time). Opting the
process out restores full speed.
"""

import ctypes
import sys
from ctypes import wintypes

_PROCESS_POWER_THROTTLING = 4                 # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_THROTTLING_CURRENT_VERSION = 1
_THROTTLING_EXECUTION_SPEED = 0x1


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [
        ("Version", wintypes.ULONG),
        ("ControlMask", wintypes.ULONG),
        ("StateMask", wintypes.ULONG),
    ]


def disable_power_throttling() -> bool:
    """Opt this process out of execution-speed throttling. Returns True on success."""
    if sys.platform != "win32":
        return False

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    kernel32.SetProcessInformation.restype = wintypes.BOOL

    # ControlMask = we manage execution speed; StateMask = 0 -> never throttle it.
    state = _PowerThrottlingState(_THROTTLING_CURRENT_VERSION, _THROTTLING_EXECUTION_SPEED, 0)
    return bool(
        kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(),
            _PROCESS_POWER_THROTTLING,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
    )
