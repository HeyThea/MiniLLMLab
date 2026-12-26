"""Compatibility alias for minillmlab.recommendation.config."""

import sys
from minillmlab.recommendation import config as _implementation

sys.modules[__name__] = _implementation
