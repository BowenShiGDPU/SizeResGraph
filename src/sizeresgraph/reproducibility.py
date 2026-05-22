from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch


LOGGER = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    if not isinstance(seed, int):
        raise TypeError(f"random seed must be an int, got {type(seed)!r}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    LOGGER.info("Random state initialized | seed=%s", seed)

