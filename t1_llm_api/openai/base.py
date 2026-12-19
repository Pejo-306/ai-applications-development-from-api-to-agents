import re
from abc import ABC

from t1_llm_api.base_client import AIClient


class BaseOpenAIClient(AIClient, ABC):
    """
    Abstract base class for OpenAI API clients.

    This class extends AIClient and adds OpenAI-specific initialization,
    particularly formatting the API key as a Bearer token for authorization.

    Attributes:
        Inherits all attributes from AIClient.
    """

    def __init__(self, endpoint: str, model_name: str, system_prompt: str, api_key: str):
        """
        Initialize the OpenAI client with Bearer token authentication.

        Args:
            endpoint (str): The OpenAI API endpoint URL.
            model_name (str): The OpenAI model identifier (e.g., 'gpt-5.6-terra').
            system_prompt (str): The system-level instruction for the model.
            api_key (str): The raw OpenAI API key (will be prefixed with 'Bearer ').

        Raises:
            ValueError: If api_key is None, empty, or contains only whitespace.
        """
        pattern = r'\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}\b'
        if not re.match(pattern, api_key):
            raise ValueError("API key is not an OpenAI API key") 

        super().__init__(endpoint=endpoint, model_name=model_name, api_key=api_key, system_prompt=system_prompt)

