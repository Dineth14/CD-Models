"""Fair, GPU-isolated inference speed and memory benchmark (``cdbench benchmark``).

Modules: ``gpu`` (telemetry), ``guard`` (idle policy, lock, contamination monitor), ``worker`` (isolated measurement),
``runner`` (sessions), ``report`` (tables, rankings, figures), ``flops`` / ``stats`` / ``models`` (helpers).
Importing this package never initialises CUDA.
"""
