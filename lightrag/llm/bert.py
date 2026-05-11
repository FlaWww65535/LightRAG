from collections.abc import AsyncIterator
import os
import re

import numpy as np
import pipmaster as pm
from sentence_transformers import SentenceTransformer
# install specific modules
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from lightrag.exceptions import (
    APIConnectionError,
    RateLimitError,
    APITimeoutError,
)
from lightrag.api import __api_version__
import numpy as np
from typing import Optional, Union
from lightrag.utils import (
    wrap_embedding_func_with_attrs,
    logger,
)
from dotenv import load_dotenv
model = SentenceTransformer(os.getenv("BERT_DIR")+os.getenv("BERT_MODEL"),device="cuda")
@wrap_embedding_func_with_attrs(embedding_dim=384, max_token_size=8192)
async def bert_embed(texts: list[str]) -> np.ndarray:
    """
    使用 huggingface 本地模型对文本进行 embedding，返回 numpy 数组
    """
    embeddings = model.encode(
        texts,
        batch_size=128,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True
    )
    return embeddings