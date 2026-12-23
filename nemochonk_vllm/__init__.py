"""Python-only vLLM plugin for Mistral NemoChonk (Mistral Large 5).

The package vendors the model implementation from vLLM PR #75326 and patches
the vLLM runtime at plugin registration time. It requires no compiled
extension; all kernels are the Python/Triton/FlashInfer kernels already shipped
in the vLLM image.
"""

__version__ = "0.1.0"
