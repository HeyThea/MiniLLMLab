"""Compatibility alias for minillmlab.training.engine."""

import sys
from minillmlab.training import engine as _implementation

sys.modules[__name__] = _implementation
