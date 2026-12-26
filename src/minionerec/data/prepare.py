"""Compatibility alias for minillmlab.recommendation.prepare."""

import sys
from minillmlab.recommendation import prepare as _implementation

sys.modules[__name__] = _implementation
