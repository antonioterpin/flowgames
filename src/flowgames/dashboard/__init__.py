"""FlowGames dashboard: a Flask web app to run + monitor the setup nodes.

Configuration is the diagnostics family's: the committed base configs and
the machine-local ``local.yaml`` overlay live in
``tests/hw_diagnostics/configs`` and are layered by
``tests.hw_diagnostics._harness.load_local_config``. That module exists only
in the repo checkout, so the dashboard imports it lazily at config-load
time -- the shipped package imports cleanly without the checkout, but
running the server requires one.
"""
