"""Compatibility alias for minillmlab.recommendation.configs."""

import sys
from minillmlab.recommendation import configs as _implementation

sys.modules[__name__] = _implementation
