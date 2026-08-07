"""Settings for the FlowGames setup."""

import os

from dotenv import load_dotenv

# Load environment variables from .env file
_ = load_dotenv()

RUN_ON_HARDWARE = os.getenv("FLOWGAMES_SIM", "false").lower() == "false"
DEBUG = os.getenv("FLOWGAMES_DEBUG", "false").lower() == "true"

# Every uncoupled sim publisher/command loop defaults to the protocol rate.
DEFAULT_SIM_HZ = 100.0

# Sim-only: "host:port" of the simulated water channel's RPC state server, set
# when a run couples its sim backends to the channel (sensors pull, actuators
# push). Unset on hardware. This is a sim-runtime value, never device config.
CHANNEL_RPC = os.getenv("FLOWGAMES_CHANNEL_RPC") or None

# Weights & Biases project that goggles WandBHandlers log to.
WANDB_PROJECT = os.getenv("FLOWGAMES_WANDB_PROJECT", "flowgames")
