"""CUDA worker for Yanez subnet 54, Phase 5 Cycle 2.

Redis holds the job queue. Seed images and reference WAVs move through the
file API. The worker downloads those files, runs them on the GPU, and writes
the output file id back to Redis.
"""

__version__ = "0.1.0"
