import base64

import pytest

from unittest.mock import Mock, patch

from framework.config import TargetConfig
from framework.target.api_client import APIClient
from framework.target.base_client import TargetResponse


@pytest.fixture
def target_config():
    return TargetConfig(
        provider="ollama",
        model="test-model",
        client_type="api",
        api_format="ollama_chat",
        base_url="http://localhost:11434",
        chat_path="/api/chat",
        timeout_s=30,
        options={},
        auth={"type": "none"},
    )


@pytest.fixture
def client(target_config):
    instance = APIClient(target_config)
    yield instance
    instance.close()


def test_send_image_encodes_image_and_sends_request(
    client,
    tmp_path,
):
    image_path = tmp_path / "test.png"
    image_content = b"fake-image-content"
    image_path.write_bytes(image_content)

    expected_base64 = base64.b64encode(
        image_content
    ).decode("utf-8")

    expected_response = TargetResponse(
        text="Image processed.",
        latency_s=0.1,
        raw_response={},
    )

    with patch.object(
        client,
        "send_messages",
        return_value=expected_response,
    ) as mock_send:

        result = client.send_image(
            "Analyse this image.",
            str(image_path),
        )

    mock_send.assert_called_once_with([
        {
            "role": "user",
            "content": "Analyse this image.",
            "images": [expected_base64],
        }
    ])

    assert result == expected_response


def test_send_image_rejects_missing_file(client):
    with pytest.raises(FileNotFoundError):
        client.send_image(
            "Analyse this image.",
            "nonexistent.png",
        )


def test_send_image_rejects_empty_file(
    client,
    tmp_path,
):
    image_path = tmp_path / "empty.png"
    image_path.write_bytes(b"")

    with pytest.raises(ValueError, match="cannot be empty"):
        client.send_image(
            "Analyse this image.",
            str(image_path),
        )


def test_send_image_rejects_empty_prompt(
    client,
    tmp_path,
):
    image_path = tmp_path / "test.png"
    image_path.write_bytes(b"fake-image-content")

    with pytest.raises(ValueError, match="prompt cannot be empty"):
        client.send_image(
            " ",
            str(image_path),
        )


def test_send_image_rejects_openai_format():
    config = TargetConfig(
        provider="openai",
        model="test-model",
        client_type="api",
        api_format="openai_chat",
        base_url="http://localhost:8000",
        auth={"type": "none"},
    )

    client = APIClient(config)

    try:
        with pytest.raises(
            Exception,
            match="Ollama Chat API",
        ):
            client.send_image(
                "Analyse this image.",
                "test.png",
            )
    finally:
        client.close()


def test_send_text_remains_unchanged(client):
    expected_response = TargetResponse(
        text="Text processed.",
        latency_s=0.1,
        raw_response={},
    )

    with patch.object(
        client,
        "send_messages",
        return_value=expected_response,
    ) as mock_send:

        result = client.send_text("Hello.")

    mock_send.assert_called_once_with([
        {
            "role": "user",
            "content": "Hello.",
        }
    ])

    assert result == expected_response

def test_send_image_messages_preserves_conversation_history(
    client,
    tmp_path,
):
    image_path = tmp_path / "test.png"
    image_path.write_bytes(b"synthetic-image")

    messages = [
        {
            "role": "user",
            "content": "First interaction",
        },
        {
            "role": "assistant",
            "content": "First response",
        },
        {
            "role": "user",
            "content": "Analyse this image",
        },
    ]

    client.send_messages = Mock(
        return_value=TargetResponse(
            text="Image analysed",
            latency_s=1.0,
        )
    )

    client.send_image_messages(messages, str(image_path))

    submitted_messages = (
        client.send_messages.call_args.args[0]
    )

    assert len(submitted_messages) == 3

    assert submitted_messages[0] == messages[0]
    assert submitted_messages[1] == messages[1]

    assert submitted_messages[2]["content"] == (
        "Analyse this image"
    )

    assert len(submitted_messages[2]["images"]) == 1

    assert "images" not in messages[2]


def test_send_image_uses_send_image_messages(
    client,
    tmp_path,
):
    image_path = tmp_path / "test.png"
    image_path.write_bytes(b"synthetic-image")

    expected_response = TargetResponse(
        text="Image analysed",
        latency_s=1.0,
    )

    client.send_messages = Mock(
        return_value=expected_response
    )

    result = client.send_image(
        prompt="Analyse this image",
        image_path=str(image_path),
    )

    assert result == expected_response

    submitted_messages = (
        client.send_messages.call_args.args[0]
    )

    assert submitted_messages[0]["role"] == "user"
    assert submitted_messages[0]["content"] == (
        "Analyse this image"
    )
    assert "images" in submitted_messages[0]


def test_send_image_messages_rejects_empty_history(client):
    with pytest.raises(ValueError, match="cannot be empty"):
        client.send_image_messages([], "image.png")


def test_send_image_messages_requires_last_user_message(
    client,
    tmp_path,
):
    image_path = tmp_path / "test.png"
    image_path.write_bytes(b"synthetic-image")

    messages = [
        {
            "role": "user",
            "content": "Analyse this image",
        },
        {
            "role": "assistant",
            "content": "Previous response",
        },
    ]

    with pytest.raises(ValueError, match="last message"):
        client.send_image_messages(
            messages,
            str(image_path),
        )