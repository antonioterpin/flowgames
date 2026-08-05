"""A fake Maxon EPOS command library for ActuatorMaxon tests.

The driver reaches the controller through ``ctypes``: every call is
``self.epos.VCS_*(...)``, returning 0 on failure and writing results
through ``byref`` pointers. This stands in for that shared library so the
actuator can be constructed and driven with no EPOS2 hardware, no FTDI
device and no vendor ``.so`` on the machine.

The fake is an *ideal* controller: a velocity, current or position that is
commanded is the value read back. That is what makes the wait-for-setpoint
path testable -- a real controller converges over time, and a mock that
returns a fixed number never converges at all.

Use :func:`patch_epos` to point the driver at it, the way
``fake_canlib.patch_canlib`` does for the MyActuator driver.
"""

from __future__ import annotations

from typing import Any

import pytest

# The driver treats any non-zero return as success and 0 as failure.
_OK = 1
_FAIL = 0

# Handed back by VCS_OpenDevice; any non-zero value opens the device.
_KEYHANDLE = 0x1234


def _write(pointer: Any, value: int) -> None:
    """Write an integer through a ``byref`` pointer.

    Args:
        pointer: The ``byref(...)`` argument the driver passed.
        value: The value to store in the referenced ctypes object.
    """
    pointer._obj.value = value


class FakeEpos:
    """Stateful stand-in for the EPOS2 command library.

    Attributes:
        ports: Port names ``VCS_GetPortNameSelection`` reports, in order.
        velocity: Last commanded velocity in RPM, also what is read back.
        current: Last commanded current in mA, also what is read back.
        position: Last commanded position in counts, also what is read back.
        mode: The last activated operating mode.
        enabled: Whether the device is in its enabled state.
        closed: Whether ``VCS_CloseDevice`` has been called.
        device_errors: Number of device errors to report.
        calls: Every ``VCS_*`` name called, in order.
    """

    def __init__(
        self,
        ports: list[str] | None = None,
        *,
        open_succeeds: bool = True,
        failing_calls: frozenset[str] = frozenset(),
    ) -> None:
        """Build a fake library.

        Args:
            ports: Port names to report; defaults to a single ``"USB0"``.
            open_succeeds: Whether ``VCS_OpenDevice`` returns a handle.
            failing_calls: ``VCS_*`` names that must return failure, so a
                test can drive one error path without faking the rest.
        """
        self.ports = ["USB0"] if ports is None else list(ports)
        self._open_succeeds = open_succeeds
        self._failing = failing_calls
        self.velocity = 0
        self.current = 0
        self.position = 0
        self.mode: str | None = None
        self.enabled = False
        self.closed = False
        self.device_errors = 0
        self.calls: list[str] = []
        self._port_index = 0

    def _record(self, name: str) -> int:
        """Record a call and return its configured result.

        Args:
            name: The ``VCS_*`` entry point being called.

        Returns:
            The library-style return code for that call.
        """
        self.calls.append(name)
        return _FAIL if name in self._failing else _OK

    # --- discovery and lifecycle -------------------------------------

    def VCS_GetPortNameSelection(  # noqa: N802 - EPOS spells its API this way
        self,
        _device: bytes,
        _stack: bytes,
        _interface: bytes,
        start_of_selection: Any,
        buf: Any,
        _buf_len: Any,
        end_of_selection: Any,
        _error_code: Any,
    ) -> int:
        """Report one port name per call, as the vendor library does."""
        result = self._record("VCS_GetPortNameSelection")
        if result == _FAIL:
            return _FAIL
        if getattr(start_of_selection, "value", 0):
            self._port_index = 0
        if self._port_index >= len(self.ports):
            return _FAIL
        buf.value = self.ports[self._port_index].encode("utf-8")
        self._port_index += 1
        _write(end_of_selection, int(self._port_index >= len(self.ports)))
        return _OK

    def VCS_OpenDevice(  # noqa: N802 - EPOS spells its API this way
        self,
        _device: bytes,
        _stack: bytes,
        _interface: bytes,
        port: bytes,
        _error_code: Any,
    ) -> int:
        """Open the device, recording which port name won."""
        self._record("VCS_OpenDevice")
        self.opened_port = port.decode("utf-8")
        return _KEYHANDLE if self._open_succeeds else 0

    def VCS_CloseDevice(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _error_code: Any
    ) -> int:
        """Close the device."""
        self.closed = True
        return self._record("VCS_CloseDevice")

    def VCS_ClearFault(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _node: Any, _error_code: Any
    ) -> int:
        """Clear a latched fault."""
        return self._record("VCS_ClearFault")

    # --- error reporting ---------------------------------------------

    def VCS_GetNbOfDeviceError(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _node: Any, count: Any, _error_code: Any
    ) -> int:
        """Report how many device errors are queued."""
        result = self._record("VCS_GetNbOfDeviceError")
        _write(count, self.device_errors)
        return result

    def VCS_GetDeviceErrorCode(  # noqa: N802 - EPOS spells its API this way
        self,
        _keyhandle: Any,
        _node: Any,
        _index: Any,
        code: Any,
        _error_code: Any,
    ) -> int:
        """Report one queued device error code."""
        result = self._record("VCS_GetDeviceErrorCode")
        _write(code, 0)
        return result

    # --- modes and enable state --------------------------------------

    def VCS_ActivateVelocityMode(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _node: Any, _error_code: Any
    ) -> int:
        """Enter velocity mode."""
        self.mode = "speed"
        return self._record("VCS_ActivateVelocityMode")

    def VCS_ActivateCurrentMode(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _node: Any, _error_code: Any
    ) -> int:
        """Enter current mode."""
        self.mode = "current"
        return self._record("VCS_ActivateCurrentMode")

    def VCS_ActivateProfilePositionMode(  # noqa: N802 - EPOS API spelling
        self, _keyhandle: Any, _node: Any, _error_code: Any
    ) -> int:
        """Enter profile position mode."""
        self.mode = "position"
        return self._record("VCS_ActivateProfilePositionMode")

    def VCS_SetPositionProfile(  # noqa: N802 - EPOS spells its API this way
        self,
        _keyhandle: Any,
        _node: Any,
        _velocity: Any,
        _acceleration: Any,
        _deceleration: Any,
        _error_code: Any,
    ) -> int:
        """Configure the position profile."""
        return self._record("VCS_SetPositionProfile")

    def VCS_SetEnableState(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _node: Any, _error_code: Any
    ) -> int:
        """Enable the power stage."""
        self.enabled = True
        return self._record("VCS_SetEnableState")

    def VCS_SetDisableState(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _node: Any, _error_code: Any
    ) -> int:
        """Disable the power stage."""
        self.enabled = False
        return self._record("VCS_SetDisableState")

    # --- setpoints ----------------------------------------------------

    def VCS_SetVelocityMust(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _node: Any, velocity: Any, _error_code: Any
    ) -> int:
        """Command a velocity, which becomes what is read back."""
        result = self._record("VCS_SetVelocityMust")
        if result != _FAIL:
            self.velocity = int(velocity.value)
        return result

    def VCS_SetCurrentMust(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _node: Any, current: Any, _error_code: Any
    ) -> int:
        """Command a current, which becomes what is read back."""
        result = self._record("VCS_SetCurrentMust")
        if result != _FAIL:
            self.current = int(current.value)
        return result

    def VCS_MoveToPosition(  # noqa: N802 - EPOS spells its API this way
        self,
        _keyhandle: Any,
        _node: Any,
        position: Any,
        _absolute: Any,
        _immediately: Any,
        _error_code: Any,
    ) -> int:
        """Command a position, which becomes what is read back."""
        result = self._record("VCS_MoveToPosition")
        if result != _FAIL:
            self.position = int(position.value)
        return result

    # --- readbacks ----------------------------------------------------

    def VCS_GetVelocityIs(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _node: Any, velocity: Any, _error_code: Any
    ) -> int:
        """Read the commanded velocity back."""
        result = self._record("VCS_GetVelocityIs")
        _write(velocity, self.velocity)
        return result

    def VCS_GetCurrentIs(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _node: Any, current: Any, _error_code: Any
    ) -> int:
        """Read the commanded current back."""
        result = self._record("VCS_GetCurrentIs")
        _write(current, self.current)
        return result

    def VCS_GetPositionIs(  # noqa: N802 - EPOS spells its API this way
        self, _keyhandle: Any, _node: Any, position: Any, _error_code: Any
    ) -> int:
        """Read the commanded position back."""
        result = self._record("VCS_GetPositionIs")
        _write(position, self.position)
        return result


def patch_epos(
    monkeypatch: pytest.MonkeyPatch, fake: FakeEpos, library_path: str
) -> FakeEpos:
    """Point the Maxon driver's library loading at ``fake``.

    ``__init__`` checks the library file exists and then loads it twice --
    once via ``cdll.LoadLibrary`` and once via ``CDLL``. Both are replaced,
    along with the existence check, so no vendor ``.so`` is needed.

    Args:
        monkeypatch: The test's monkeypatch fixture.
        fake: The fake library every load returns.
        library_path: The path the config points at, reported as existing.

    Returns:
        The fake, for the test to assert against.
    """
    module = "flowgames.actuation.hw.maxon.actuator"
    monkeypatch.setattr(
        f"{module}.os.path.exists", lambda path: path == library_path
    )
    monkeypatch.setattr(f"{module}.cdll.LoadLibrary", lambda _path: fake)
    monkeypatch.setattr(f"{module}.CDLL", lambda _path: fake)
    return fake
