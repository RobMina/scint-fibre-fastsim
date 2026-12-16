"""scint-fibre-fastsim: scintillator + WLS-fibre optical MC and table generation.

Share fibre/WLS transport and the table contract across experiments. Photosensor
response and offline table formats live in backends (Mu2e SiPM, NOvA APD, generic
channel readout). Experiment values are named presets (``presets``).
"""

__version__ = "0.1.7"

from . import backends, core, geometry, response, validation
from . import presets

__all__ = ["backends", "core", "geometry", "presets", "response", "validation", "__version__"]
