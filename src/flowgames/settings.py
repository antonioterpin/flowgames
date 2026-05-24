"""Settings for the FlowGames setup."""

import os

from dotenv import load_dotenv

# Load environment variables from .env file
_ = load_dotenv()

RUN_ON_HARDWARE = os.getenv("FLOWGAMES_SIM", "false").lower() == "false"
DEBUG = os.getenv("FLOWGAMES_DEBUG", "false").lower() == "true"

# Weights & Biases project that goggles WandBHandlers log to.
WANDB_PROJECT = os.getenv("FLOWGAMES_WANDB_PROJECT", "FlowGames")
