"""Compatibility alias for minillmlab.recommendation.prompts."""

import sys
from minillmlab.recommendation import prompts as _implementation

sys.modules[__name__] = _implementation
