"""FlowGames dashboard: a Flask web app to run + monitor the setup nodes.

Configuration is the diagnostics family's: base YAMLs are layered with the
machine-local ``local.yaml`` by
``tests.hw_diagnostics._harness.load_local_config``. The dashboard needs these
checkout tools and experiment configs, so run it from the repository root.
"""
