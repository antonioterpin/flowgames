"""Load the exact PR utility artifact without upgrading the hardware environment."""
import hashlib
import importlib.util
import json
from pathlib import Path
_artifact = Path(__file__).resolve().parents[2]/'results/pinball_specialization/flowgym_utilities'
PROVENANCE = json.loads((_artifact/'provenance.json').read_text())
_source = _artifact/'diagnostics.py'
assert hashlib.sha256(_source.read_bytes()).hexdigest() == PROVENANCE['sha256']
_spec = importlib.util.spec_from_file_location('experiment_flowgym_diagnostics',_source)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
particle_support_mask = _module.particle_support_mask
flow_pair_diagnostics = _module.flow_pair_diagnostics
