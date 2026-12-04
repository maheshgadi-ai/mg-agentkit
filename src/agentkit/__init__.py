"""agentkit: shared building blocks for LLM agent apps.

Subpackages, from lowest layer to highest:
- `agentkit.config`: settings, the model and image-model catalogs, deprecation guard,
  profile loading.
- `agentkit.observability`: optional Langfuse tracing and JSON logging.
- `agentkit.llm`: provider-neutral LLM interface (with image inputs), the role router,
  the budget cap, and the image generation/edit client.
- `agentkit.tools`: `BaseTool`.
- `agentkit.agents`: `BaseAgent`.
"""

import logging

__version__ = "0.3.1"

# Library convention: emit nothing unless the app configures logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())
