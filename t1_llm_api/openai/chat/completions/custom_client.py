import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.openai.base import BaseOpenAIClient


class CustomOpenAIClient(BaseOpenAIClient):
    """
    Custom HTTP client for OpenAI Chat Completions API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, providing more control over the HTTP layer and demonstrating
    how to interact with the API directly.
    """

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response using raw HTTP POST request.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The AI's response message.

        Raises:
            ValueError: If the API response contains no choices.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            The system prompt is automatically prepended to the messages.
            The response is printed to stdout before being returned.
        """
        if not messages:
            raise ValueError("Please provide a user message")
        if messages[0].role != Role.SYSTEM:
            system_message = Message(
                role=Role.SYSTEM,
                content=self._system_prompt
            )
            messages = [system_message] + messages

        headers = {
            'Authorization': f'Bearer {self._api_key}',
            'Content-Type': 'application/json'
        }

        payload = {
            'model': self._model_name,
            'messages': [message.to_dict() for message in messages],
        }
        response = requests.post(
            self._endpoint,
            headers=headers,
            json=payload,
            timeout=30
        )
        if not response.ok:
            print(response.text)
            response.raise_for_status()
        data = response.json()

        output_text = data['choices'][0]['message']['content']
        print(output_text)
        return Message(role=Role.ASSISTANT, content=output_text)

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with Server-Sent Events (SSE).

        The response is streamed token-by-token using OpenAI's SSE format,
        with each chunk printed immediately as it arrives.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The complete AI response message after all chunks are received.

        Note:
            The system prompt is automatically prepended to the messages.
            Each token is printed to stdout as it arrives.
            Uses Server-Sent Events (SSE) format where each line starts with "data: ".
        """
        if not messages:
            raise ValueError("Please provide a user message")
        if messages[0].role != Role.SYSTEM:
            system_message = Message(
                role=Role.SYSTEM,
                content=self._system_prompt
            )
            messages = [system_message] + messages

        headers = {
            'Authorization': f'Bearer {self._api_key}',
            'Content-Type': 'application/json'
        }

        payload = {
            'model': self._model_name,
            'messages': [message.to_dict() for message in messages],
            'stream': True,
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(
                self._endpoint,
                headers=headers,
                json=payload,
                timeout=30
            ) as response:
                if not response.ok:
                    print(response.text)
                    response.raise_for_status()
                
                response_text = ''
                async for chunk in response.content:
                    line = chunk.decode().strip()
                    if not line.startswith('data: '):
                        continue

                    data = line[len('data: '):]
                    if data == '[DONE]':
                        break

                    decoded = json.loads(data)
                    if decoded['choices']:
                        delta = decoded['choices'][0]['delta'].get('content')
                        if delta:
                            print(delta, end='', flush=True)
                            response_text += delta
                print()
                return Message(
                    role=Role.ASSISTANT,
                    content=response_text
                )

