"""Compatibility alias for minillmlab.recommendation.training."""

import sys
from minillmlab.recommendation import training as _implementation

sys.modules[__name__] = _implementation
