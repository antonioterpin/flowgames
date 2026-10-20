"""Exercise the Kvaser installer with an isolated filesystem and commands.

Only ordinary file utilities are real. Every privileged command is replaced,
and PATH contains no fallback to the host's driver or package tools.
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODULES = (
    "kvcommon",
    "leaf",
    "mhydra",
    "kvpcican",
    "kvpcicanII",
    "kvpciefd",
    "usbcanII",
    "kvvirtualcan",
)

_COMMAND_STUB = r"""#!/usr/bin/env python3
import json
import os
import sys
import tempfile
from pathlib import Path

root = Path(os.environ["KVASER_TEST_ROOT"])
tool = Path(sys.argv[0]).name
args = sys.argv[1:]
state_file = root / "state.json"
state = json.loads(state_file.read_text())
fault = state.get("fault", "")
modules = state["modules"]
module_root = root / "modules"
with (root / "commands.jsonl").open("a") as log:
    log.write(json.dumps([tool, *args]) + "\n")

if tool == "id":
    print("1000" if fault == "nonroot" else "0")
elif tool == "uname":
    print("test-kernel")
elif tool == "readlink":
    path = Path(args[-1])
    if args[-1] == "/lib/modules/test-kernel":
        path = module_root
    print(path.resolve())
elif tool == "mktemp":
    is_backup = args[-1].startswith("/var/backups/")
    parent = root / ("backups" if is_backup else "work")
    parent.mkdir(exist_ok=True)
    print(tempfile.mkdtemp(dir=parent))
elif tool == "lsmod":
    if fault == "module-list":
        sys.exit("Cannot inspect modules")
    print("Module Size Used by")
    for module in state["loaded"]:
        print(module, "1234 0")
elif tool == "modprobe":
    if args[0] != "-r":
        sys.exit("Unexpected modprobe invocation")
    if fault == "busy":
        sys.exit("Module in use")
    state["loaded"].pop(args[-1], None)
elif tool == "make":
    if args[-1] == "dkms_install":
        if fault == "install":
            sys.exit("DKMS build failed")
        target = module_root / "updates/dkms"
        target.mkdir(parents=True, exist_ok=True)
        for module in modules:
            mixed = fault == "mixed" and module == "leaf"
            version = "8.52" if mixed else "8.53"
            (target / (module + ".ko.zst")).write_text(version)
        if fault == "duplicate":
            (target / "mhydra.ko").write_text("8.52")
        if fault == "missing":
            (target / "leaf.ko.zst").unlink()
        state["loaded"] = {"kvcommon": "new-kvcommon"}
elif tool == "modinfo":
    field, module = args[1:]
    candidates = sorted(module_root.rglob(module + ".ko*"))
    if not candidates:
        sys.exit("No such module")
    if field == "filename":
        print(candidates[0])
    elif field == "version":
        print(candidates[0].read_text())
    elif field == "srcversion":
        print("new-" + module)
    else:
        sys.exit("Unexpected modinfo field")
elif tool == "cat":
    module = Path(args[0]).parent.name
    print(state["loaded"][module])
elif tool == "fix-kvaser-driver.sh":
    if args != ["--persist"]:
        sys.exit("Missing persistent binding")
    if fault == "bind":
        sys.exit("Could not bind adapter")
    if fault != "not-loaded":
        state["loaded"]["mhydra"] = "new-mhydra"
    if fault == "loaded-mismatch":
        state["loaded"]["kvcommon"] = "old-kvcommon"
elif tool == "dkms":
    print("linuxcan/5.53, test-kernel, x86_64: installed")
elif tool == "curl":
    sys.exit("Tests must not download anything")
elif tool not in ("apt-get", "depmod", "ldconfig"):
    sys.exit("Unexpected tool: " + tool)
state_file.write_text(json.dumps(state))
"""


@dataclass
class InstallerHost:
    """An isolated host on which to execute the unmodified shell script."""

    root: Path
    script: Path
    archive: Path

    def run(self, fault: str = "") -> subprocess.CompletedProcess[str]:
        """Run with fake privileged tools and return all output."""
        state_file = self.root / "state.json"
        state = json.loads(state_file.read_text())
        state["fault"] = fault
        state_file.write_text(json.dumps(state))
        return subprocess.run(
            ["/bin/bash", str(self.script), str(self.archive)],
            env={
                **os.environ,
                "PATH": str(self.root / "bin"),
                "KVASER_TEST_ROOT": str(self.root),
            },
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def commands(self) -> list[list[str]]:
        """Read the fake system-command invocation log."""
        return [
            json.loads(line)
            for line in (self.root / "commands.jsonl").read_text().splitlines()
        ]

    def seed_old_modules(self) -> None:
        """Reproduce the unmanaged .ko and DKMS .ko.zst collision."""
        target = self.root / "modules/updates/dkms"
        target.mkdir(parents=True)
        for module in _MODULES:
            (target / f"{module}.ko").write_text("8.52")
            (target / f"{module}.ko.zst").write_text("8.53")
        # Also cover old manual-install locations and compression formats.
        legacy = self.root / "modules/kernel/drivers/usb/misc"
        legacy.mkdir(parents=True)
        (legacy / "mhydra.ko.xz").write_text("8.51")
        (legacy / "leaf.ko.gz").write_text("8.51")


@pytest.fixture
def installer_host(tmp_path: Path) -> InstallerHost:
    """Prepare a fake archive and a closed PATH with no privileged tools."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # These utilities only operate on paths inside the fixture's filesystem.
    for name in ("tar", "gzip", "find", "rm", "mkdir", "mv", "dirname", "grep"):
        executable = shutil.which(name)
        assert executable is not None, f"Test requires the {name} utility."
        (bin_dir / name).symlink_to(executable)
    (bin_dir / "python3").symlink_to(sys.executable)
    stub = bin_dir / "stub"
    stub.write_text(_COMMAND_STUB)
    stub.chmod(0o755)
    for name in (
        "id",
        "uname",
        "readlink",
        "mktemp",
        "lsmod",
        "modprobe",
        "make",
        "modinfo",
        "cat",
        "dkms",
        "apt-get",
        "depmod",
        "ldconfig",
        "curl",
    ):
        (bin_dir / name).symlink_to(stub)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "install-kvaser-driver.sh"
    shutil.copyfile(_REPO_ROOT / "scripts" / script.name, script)
    (scripts / "fix-kvaser-driver.sh").symlink_to(stub)
    source = tmp_path / "archive/linuxcan"
    (source / "canlib").mkdir(parents=True)
    for name in ("Makefile", "dkms.conf", "canlib/Makefile"):
        (source / name).touch()
    archive = tmp_path / "linuxcan.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(source, arcname="linuxcan")
    (tmp_path / "modules").mkdir()
    (tmp_path / "state.json").write_text(
        json.dumps(
            {
                "modules": _MODULES,
                "loaded": {
                    "kvvirtualcan": "old-virtual",
                    "kvcommon": "old-common",
                },
            }
        )
    )
    return InstallerHost(tmp_path, script, archive)


def test_upgrade_removes_collisions_and_preserves_other_modules(
    installer_host: InstallerHost,
) -> None:
    """The reported 8.52/8.53 collision is repaired without broad deletion."""
    host = installer_host
    host.seed_old_modules()
    unrelated = host.root / "modules/updates/dkms/nvidia.ko"
    unrelated.write_text("untouched")
    other_kernel = host.root / "other-kernel/mhydra.ko"
    other_kernel.parent.mkdir()
    other_kernel.write_text("untouched")
    result = host.run()
    assert result.returncode == 0, result.stdout + result.stderr
    for module in _MODULES:
        assert list((host.root / "modules").rglob(f"{module}.ko*")) == [
            host.root / f"modules/updates/dkms/{module}.ko.zst"
        ], f"Only the current {module} build should remain."
    backups = list((host.root / "backups").iterdir())
    assert len(backups) == 1, "The previous stack must have one backup."
    assert (
        backups[0] / "updates/dkms/mhydra.ko"
    ).read_text() == "8.52", (
        "Backup must preserve the old module's bytes and relative path."
    )
    assert (
        unrelated.read_text() == other_kernel.read_text() == "untouched"
    ), "Other drivers and kernels must remain untouched."
    commands = host.commands()
    assert commands.index(["modprobe", "-r", "kvvirtualcan"]) < commands.index(
        ["modprobe", "-r", "kvcommon"]
    ), "Dependents must be unloaded before kvcommon."
    assert (
        "Verified linuxcan module version 8.53" in result.stdout
    ), "Success requires a verified installed and loaded stack."


def test_fresh_install_and_rerun_succeed(installer_host: InstallerHost) -> None:
    """No old modules is valid, and reinstalling remains safe."""
    for _ in range(2):
        result = installer_host.run()
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("fault", ["busy", "module-list"])
def test_unload_failure_aborts_before_replacing_modules(
    installer_host: InstallerHost,
    fault: str,
) -> None:
    """Uncertain or busy loaded drivers must block destructive upgrade work."""
    host = installer_host
    host.seed_old_modules()
    result = host.run(fault)
    assert result.returncode != 0, "An unload failure must abort installation."
    assert not (host.root / "backups").exists(), "No files should be moved."
    assert (
        host.root / "modules/updates/dkms/mhydra.ko"
    ).exists(), "The installed stack must remain intact when unload fails."
    assert not any(
        c[-1] == "dkms_install" for c in host.commands()
    ), "Do not run the vendor install after a failed unload."


@pytest.mark.parametrize(
    "fault",
    [
        "install",
        "mixed",
        "duplicate",
        "missing",
        "bind",
        "loaded-mismatch",
        "not-loaded",
    ],
)
def test_failed_upgrade_retains_backup_and_never_reports_success(
    installer_host: InstallerHost,
    fault: str,
) -> None:
    """Build, lookup, binding and loaded-build failures remain visible."""
    host = installer_host
    host.seed_old_modules()
    result = host.run(fault)
    assert result.returncode != 0, f"{fault} must fail: {result.stdout}"
    assert "Installation incomplete" in result.stderr, result.stderr
    assert (
        "Verified linuxcan" not in result.stdout
    ), "A partial installation must not be reported as successful."
    assert list(
        (host.root / "backups").rglob("mhydra.ko")
    ), "Backups must survive the EXIT cleanup on installation failure."


def test_invalid_archive_stops_before_host_changes(
    installer_host: InstallerHost,
) -> None:
    """An incorrect download must fail before installing or unloading."""
    host = installer_host
    with tarfile.open(host.archive, "w:gz"):
        pass
    result = host.run()
    assert result.returncode != 0, "An empty archive is invalid."
    assert not any(
        c[0] in ("apt-get", "modprobe", "make") for c in host.commands()
    ), "Archive validation must precede package and driver changes."
