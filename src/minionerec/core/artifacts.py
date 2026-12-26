"""Compatibility alias for minillmlab.artifacts."""

import sys
from minillmlab import artifacts as _implementation

sys.modules[__name__] = _implementation
