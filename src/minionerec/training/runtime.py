"""Compatibility alias for minillmlab.training.runtime."""

import sys
from minillmlab.training import runtime as _implementation

sys.modules[__name__] = _implementation
