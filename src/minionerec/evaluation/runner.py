"""Compatibility alias for minillmlab.recommendation.evaluation."""

import sys
from minillmlab.recommendation import evaluation as _implementation

sys.modules[__name__] = _implementation
