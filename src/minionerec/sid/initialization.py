"""Compatibility alias for minillmlab.recommendation.initialization."""

import sys
from minillmlab.recommendation import initialization as _implementation

sys.modules[__name__] = _implementation
