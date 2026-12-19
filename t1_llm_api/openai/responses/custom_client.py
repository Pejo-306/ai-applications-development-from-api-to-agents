import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.openai.base import BaseOpenAIClient


class CustomOpenAIResponsesClient(BaseOpenAIClient):
    """
    Custom HTTP client for OpenAI Responses API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, demonstrating how to interact with the Responses API directly
    and handle its unique event-based streaming format.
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
            ValueError: If the API response contains no output text.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            Uses the Responses API format with 'instructions' and 'input' parameters.
            The response is printed to stdout before being returned.
        """
        if not messages:
            raise ValueError("Please provide a user message")

        headers = {
            'Authorization': f'Bearer {self._api_key}',
            'Content-Type': 'application/json',
        }

        payload = {
            'model': self._model_name,
            'instructions': self._system_prompt,
            'input': [message.to_dict() for message in messages],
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

        output_text = ''.join(
            part['text']
            for item in data.get('output', [])
            if item.get('type') == 'message'
            for part in item.get('content', [])
            if part.get('type') == 'output_text'
        )
        if not output_text:
            raise ValueError("API response contains no output text")
        print(output_text)
        return Message(
            role=Role.ASSISTANT,
            content=output_text
        )

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with event-based streaming.

        The Responses API uses a different SSE format than Chat Completions,
        with explicit event types and data fields.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The complete AI response message after all deltas are received.

        Note:
            Uses event-based Server-Sent Events (SSE) format.
            Listens for 'response.output_text.delta' events to build the response.
            Each line with "event: " specifies the event type, followed by "data: " with the payload.
        """
        if not messages:
            raise ValueError("Please provide a user message")

        headers = {
            'Authorization': f'Bearer {self._api_key}',
            'Content-Type': 'application/json',
        }

        payload = {
            'model': self._model_name,
            'instructions': self._system_prompt,
            'input': [message.to_dict() for message in messages],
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
                read_event_data = False
                async for chunk in response.content:
                    line = chunk.decode().strip()

                    if line.startswith('event: '):
                        event_type = line[len('event: '):]
                        if event_type == 'response.output_text.delta':
                            read_event_data = True
                        continue

                    if read_event_data and line.startswith('data: '):
                        data = line[len('data: '):]
                        decoded = json.loads(data)
                        delta = decoded['delta']
                        print(delta, end='', flush=True)
                        response_text += delta
                        read_event_data = False

                print()
                return Message(
                    role=Role.ASSISTANT,
                    content=response_text
                )



        #TODO:
        # https://developers.openai.com/api/docs/guides/text?lang=curl
        # - Prepare headers with authorization and content type
        # - Prepare input messages
        # - Execute post request to AI API (use `aiohttp`)
        # - Handle stream with events
        # - Parse response
        # - Print chunks to console
        # - Return ASSISTANT message
        raise NotImplementedError
