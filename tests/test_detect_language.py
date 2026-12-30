"""Tests for the automatic language detection option."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.components.stt import DATA_COMPONENT, SpeechResultState
from homeassistant.const import CONF_API_KEY, CONF_MODEL, CONF_NAME
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.openai_whisper_cloud.config_flow import _entry_options
from custom_components.openai_whisper_cloud.const import (
    CONF_DETECT_LANGUAGE,
    CONF_PROVIDER_TYPE,
    DOMAIN,
)
from custom_components.openai_whisper_cloud.stt import OpenAIWhisperEntity
from custom_components.openai_whisper_cloud.whisper_provider import get_provider

from .test_config_flow import builtin_entry, get_field, start_reconfigure
from .test_stt import entity, fast_stream, make_metadata

# These tests talk to scripted local HTTP servers; the plugin restricts
# real sockets to 127.0.0.1.
pytestmark = pytest.mark.usefixtures("socket_enabled")


async def setup_entity(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    provider_key: str,
    model: str,
    detect: bool | None,
) -> OpenAIWhisperEntity:
    """Set up a config entry; ``detect=None`` was saved without the option."""
    # Built-in providers have fixed URLs; point them at the local server.
    monkeypatch.setattr(
        "custom_components.openai_whisper_cloud.stt.get_provider",
        lambda key: dataclasses.replace(get_provider(key), base_url=url),
    )
    options: dict[str, Any] = {CONF_MODEL: model}
    if detect is not None:
        options[CONF_DETECT_LANGUAGE] = detect
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=2,
        minor_version=1,
        data={
            CONF_PROVIDER_TYPE: provider_key,
            CONF_NAME: "Detector",
            CONF_API_KEY: "k",
        },
        options=options,
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return next(
        item
        for item in hass.data[DATA_COMPONENT].entities
        if isinstance(item, OpenAIWhisperEntity)
    )


@pytest.mark.parametrize("detect", [True, False, None])
@pytest.mark.parametrize(
    ("model", "field", "sent"),
    [("whisper-1", "language", "zh"), ("gpt-transcribe", "languages[]", "zh-cn")],
)
async def test_language_field(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    transcription_server_factory: Any,
    model: str,
    field: str,
    sent: str,
    detect: bool | None,
) -> None:
    """The language field is left out only when detection is switched on."""
    server = await transcription_server_factory([(200, None)])
    test_entity = await setup_entity(
        hass, monkeypatch, server.url, "openai", model, detect
    )

    result = await test_entity.async_process_audio_stream(
        make_metadata(language="zh-CN"), fast_stream()
    )

    assert result.result is SpeechResultState.SUCCESS
    assert server.requests[0]["fields"].get(field) == (None if detect else sent)
    # Home Assistant is offered the same languages either way.
    assert (
        test_entity.supported_languages
        == get_provider("openai").get_model(model).languages
    )


@pytest.mark.parametrize("detect", [True, False])
async def test_mimo_asr_options(
    hass: Any,
    monkeypatch: pytest.MonkeyPatch,
    transcription_server_factory: Any,
    detect: bool,
) -> None:
    """The MiMo request carries asr_options only when detection is off."""
    server = await transcription_server_factory(
        [(200, {"choices": [{"message": {"content": "hello there"}}]})]
    )
    test_entity = await setup_entity(
        hass, monkeypatch, server.url, "xiaomimimo", "mimo-v2.5-asr", detect
    )

    await test_entity.async_process_audio_stream(
        make_metadata(language="zh-CN"), fast_stream()
    )

    assert server.requests[0]["json"].get("asr_options") == (
        None if detect else {"language": "zh"}
    )


async def test_not_applied_when_a_language_is_required(
    hass: Any, transcription_server_factory: Any
) -> None:
    """Cohere still gets the language if the option is stored as on."""
    server = await transcription_server_factory([(200, None)])
    provider = dataclasses.replace(
        get_provider("cohere"),
        base_url=server.url,
        transcription_path="/v1/audio/transcriptions",
    )
    test_entity = entity(hass, provider=provider, detect_language=True)

    result = await test_entity.async_process_audio_stream(
        make_metadata(), fast_stream()
    )

    assert result.result is SpeechResultState.SUCCESS
    assert server.requests[0]["fields"]["language"] == "en"


def test_not_saved_when_a_language_is_required() -> None:
    """A submitted value is dropped for providers that cannot detect."""
    options = _entry_options(
        get_provider("cohere"),
        {CONF_MODEL: "cohere-transcribe-03-2026", CONF_DETECT_LANGUAGE: True},
    )
    assert CONF_DETECT_LANGUAGE not in options


async def test_reconfigure_prefills_and_saves(hass: Any) -> None:
    """Reconfigure shows the stored choice and saves the submitted one."""
    base = builtin_entry()
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=2,
        minor_version=1,
        data=dict(base.data),
        options={**base.options, CONF_DETECT_LANGUAGE: True},
    )
    result = await start_reconfigure(hass, entry)
    marker, _ = get_field(result, CONF_DETECT_LANGUAGE)
    assert marker.description["suggested_value"] is True

    with patch(
        "custom_components.openai_whisper_cloud.config_flow.validate_builtin_provider",
        new=AsyncMock(),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {"name": "Detector", "model": "whisper-1", CONF_DETECT_LANGUAGE: False},
        )

    assert result["reason"] == "reconfigure_successful"
    assert entry.options[CONF_DETECT_LANGUAGE] is False


async def test_options_form_prefills(hass: Any) -> None:
    """The options form starts from the stored choice."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=2,
        minor_version=1,
        data={CONF_PROVIDER_TYPE: "openai", CONF_NAME: "D", CONF_API_KEY: "k"},
        options={CONF_MODEL: "whisper-1", CONF_DETECT_LANGUAGE: True},
    )
    entry.add_to_hass(hass)

    result = await hass.config_entries.options.async_init(entry.entry_id)

    marker, _ = get_field(result, CONF_DETECT_LANGUAGE)
    assert marker.default() is True


def test_every_form_labels_the_option() -> None:
    """Each form that offers the option has a label and a description."""
    component = Path(__file__).parent.parent / "custom_components"
    strings = json.loads(
        (component / "openai_whisper_cloud" / "strings.json").read_text("utf-8")
    )
    steps = [strings["config"]["step"][s] for s in ("whisper", "custom")]
    steps += [strings["config"]["step"]["reconfigure"]]
    steps += [strings["options"]["step"]["init"]]
    for step in steps:
        assert step["data"][CONF_DETECT_LANGUAGE]
        assert step["data_description"][CONF_DETECT_LANGUAGE]
