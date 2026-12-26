"""Compatibility alias for minillmlab.recommendation.catalog."""

import sys
from minillmlab.recommendation import catalog as _implementation

sys.modules[__name__] = _implementation
