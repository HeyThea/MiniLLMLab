"""Compatibility alias for minillmlab.recommendation.metrics."""

import sys
from minillmlab.recommendation import metrics as _implementation

sys.modules[__name__] = _implementation
