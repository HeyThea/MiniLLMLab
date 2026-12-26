"""Compatibility alias for minillmlab.recommendation.compare."""

import sys
from minillmlab.recommendation import compare as _implementation

sys.modules[__name__] = _implementation
