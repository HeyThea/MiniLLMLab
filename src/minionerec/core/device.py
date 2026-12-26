"""Compatibility alias for minillmlab.device."""

import sys
from minillmlab import device as _implementation

sys.modules[__name__] = _implementation
