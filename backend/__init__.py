"""Healthcare RAG backend package."""

import os

# Prevent OpenBLAS thread-buffer allocation failures on Windows
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
