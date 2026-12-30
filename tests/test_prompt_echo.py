"""Tests for dropping transcripts that read the prompt back."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.components.homeassistant.exposed_entities import (
    async_expose_entity,
)
from homeassistant.components.stt import DATA_COMPONENT, SpeechResultState
from homeassistant.const import CONF_API_KEY, CONF_MODEL, CONF_NAME
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.openai_whisper_cloud.const import (
    CONF_BASE_URL,
    CONF_DROP_PROMPT_ECHO,
    CONF_PROMPT,
    CONF_PROVIDER_TYPE,
    DOMAIN,
)
from custom_components.openai_whisper_cloud.prompt_echo import is_prompt_echo
from custom_components.openai_whisper_cloud.stt import OpenAIWhisperEntity
from custom_components.openai_whisper_cloud.whisper_provider import get_provider

from .test_config_flow import builtin_entry, get_field, start_reconfigure
from .test_stt import entity, fast_stream, make_metadata

# These tests talk to scripted local HTTP servers; the plugin restricts
# real sockets to 127.0.0.1.
pytestmark = pytest.mark.usefixtures("socket_enabled")

PROMPT = (
    "Bedroom, Dining Room, Garage, Hallway, Kitchen, Office, Study, Upstairs, "
    "Top Floor, Living Room Light, Office Lamp"
)


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("transcript", "echo"),
    [
        pytest.param(
            "Upstairs, Top Floor, Living Room Light, Office Lamp",
            True,
            id="from-the-middle-of-the-list",
        ),
        pytest.param(
            "The office, study, up stairs, top floor, office lamp.",
            True,
            id="leading-the",
        ),
        pytest.param(
            "BEDROOM, diningroom, Garage.", True, id="case-spacing-punctuation"
        ),
        pytest.param(
            "Kitchen, Bedroom, Dining Room, Garage", True, id="run-after-the-start"
        ),
        pytest.param(
            "Turn off the bedroom, dining room, garage, hallway, and kitchen lights",
            False,
            id="first-item-not-a-name",
        ),
        pytest.param(
            "Then bedroom, dining room, garage, off.",
            False,
            id="only-the-word-the-is-removed",
        ),
        pytest.param("Garage, Bedroom, Dining Room", False, id="not-in-prompt-order"),
        pytest.param("Bedroom, Dining Room", False, id="under-three-items"),
        pytest.param("Bedroom, Garage, Hallway", False, id="skips-a-name"),
        pytest.param(
            "Bedroom. Dining Room. Garage.", False, id="full-stop-does-not-separate"
        ),
        pytest.param("", False, id="nothing-heard"),
        pytest.param("Office, Study, and Upstairs.", False, id="accepted-miss"),
        pytest.param(
            "Bedroom, dining room, garage, off.", True, id="accepted-false-hit"
        ),
    ],
)
def test_rule(transcript: str, echo: bool) -> None:
    """Each part of the echo rule decides as documented."""
    assert is_prompt_echo(transcript, PROMPT) is echo


@pytest.mark.parametrize("separator", [",", "\uff0c", "\u3001", ";", ":", "\n"])
def test_separators(separator: str) -> None:
    """Every kind of list separator splits the transcript into items."""
    transcript = separator.join(["Bedroom", "Dining Room", "Garage"])
    assert is_prompt_echo(transcript, PROMPT)


def test_prompt_with_one_name_per_line() -> None:
    """A template may put each name on its own line, with blank lines."""
    prompt = "Bedroom\nDining Room\n\nGarage\n"
    assert is_prompt_echo("Bedroom, Dining Room, Garage", prompt)


def test_the_stays_when_it_is_part_of_the_name() -> None:
    """A name that starts with "the" still matches."""
    prompt = "The Den, Hallway, Garage"
    assert is_prompt_echo("The Den, Hallway, Garage", prompt)


def test_the_is_ignored_despite_a_name_with_it() -> None:
    """Another name that starts with "the" does not stop it being dropped."""
    prompt = "Office, Study, Upstairs, The Office"
    assert is_prompt_echo("The Office, Study, Upstairs", prompt)


def test_digits_tell_names_apart() -> None:
    """Numbered names are different names."""
    prompt = "Lamp 1, Lamp 2, Lamp 3"
    assert not is_prompt_echo("Lamp 4, Lamp 5, Lamp 6", prompt)


# ---------------------------------------------------------------------------
# the entity
# ---------------------------------------------------------------------------


async def expose_lights(hass: Any, names: list[str]) -> None:
    """Expose one light per name to Assist."""
    assert await async_setup_component(hass, "homeassistant", {})
    registry = er.async_get(hass)
    for number, name in enumerate(names):
        light = registry.async_get_or_create("light", "test", str(number))
        hass.states.async_set(light.entity_id, "on", {"friendly_name": name})
        async_expose_entity(hass, "conversation", light.entity_id, True)


@pytest.mark.parametrize(
    ("stored", "heard", "text"),
    [
        pytest.param(True, "Bedroom, Garage, Hallway", "", id="on-echo"),
        pytest.param(True, "turn on the garage", "turn on the garage", id="on-command"),
        pytest.param(
            False,
            "Bedroom, Garage, Hallway",
            "Bedroom, Garage, Hallway",
            id="off",
        ),
        pytest.param(
            None,
            "Bedroom, Garage, Hallway",
            "Bedroom, Garage, Hallway",
            id="entry-without-the-option",
        ),
    ],
)
async def test_entity_with_assist_prompt(
    hass: Any,
    transcription_server_factory: Any,
    caplog: pytest.LogCaptureFixture,
    stored: bool | None,
    heard: str,
    text: str,
) -> None:
    """With the option on, an echo of the rendered prompt becomes no speech."""
    caplog.set_level(logging.DEBUG, logger="custom_components.openai_whisper_cloud")
    await expose_lights(hass, ["Hallway", "Garage", "Bedroom"])
    server = await transcription_server_factory([(200, {"text": heard})])
    options = {CONF_MODEL: "whisper-1", CONF_PROMPT: "{{ assist_entity_names }}"}
    if stored is not None:
        options[CONF_DROP_PROMPT_ECHO] = stored
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=2,
        minor_version=1,
        data={
            CONF_PROVIDER_TYPE: "custom",
            CONF_NAME: "Echo",
            CONF_BASE_URL: server.url,
        },
        options=options,
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    test_entity = next(
        item
        for item in hass.data[DATA_COMPONENT].entities
        if isinstance(item, OpenAIWhisperEntity)
    )

    result = await test_entity.async_process_audio_stream(
        make_metadata(), fast_stream()
    )

    assert server.requests[0]["fields"]["prompt"] == "Bedroom, Garage, Hallway"
    assert result.result is SpeechResultState.SUCCESS
    assert result.text == text
    logged = " ".join(
        record.getMessage()
        for record in caplog.records
        if record.name.startswith("custom_components.openai_whisper_cloud")
    )
    assert ("reads the prompt back" in logged) is (text == "")
    for name in ("Bedroom", "Garage", "Hallway"):
        assert name not in logged


async def test_failure_is_still_an_error(
    hass: Any, transcription_server_factory: Any
) -> None:
    """A failed transcription is not mistaken for silence."""
    server = await transcription_server_factory([(400, "provider failure")])
    test_entity = entity(hass, url=server.url, prompt=PROMPT, drop_prompt_echo=True)

    result = await test_entity.async_process_audio_stream(
        make_metadata(), fast_stream()
    )

    assert result.result is SpeechResultState.ERROR


async def test_not_applied_without_prompt_support(
    hass: Any, transcription_server_factory: Any
) -> None:
    """A provider that is sent no prompt cannot have echoed it."""
    heard = "Bedroom, Dining Room, Garage"
    server = await transcription_server_factory([(200, {"text": heard})])
    provider = dataclasses.replace(
        get_provider("cohere"),
        base_url=server.url,
        transcription_path="/v1/audio/transcriptions",
    )
    test_entity = entity(hass, provider=provider, prompt=PROMPT, drop_prompt_echo=True)

    result = await test_entity.async_process_audio_stream(
        make_metadata(), fast_stream()
    )

    assert "prompt" not in server.requests[0]["fields"]
    assert result.text == heard


# ---------------------------------------------------------------------------
# forms
# ---------------------------------------------------------------------------


async def test_reconfigure_prefills_and_saves(hass: Any) -> None:
    """Reconfigure shows the stored choice and saves the submitted one."""
    base = builtin_entry()
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=2,
        minor_version=1,
        data=dict(base.data),
        options={**base.options, CONF_DROP_PROMPT_ECHO: True},
    )
    result = await start_reconfigure(hass, entry)
    marker, _ = get_field(result, CONF_DROP_PROMPT_ECHO)
    assert marker.description["suggested_value"] is True

    with patch(
        "custom_components.openai_whisper_cloud.config_flow.validate_builtin_provider",
        new=AsyncMock(),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {"name": "Echo", "model": "whisper-1", CONF_DROP_PROMPT_ECHO: False},
        )

    assert result["reason"] == "reconfigure_successful"
    assert entry.options[CONF_DROP_PROMPT_ECHO] is False


async def test_options_form_prefills(hass: Any) -> None:
    """The options form starts from the stored choice."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=2,
        minor_version=1,
        data={CONF_PROVIDER_TYPE: "openai", CONF_NAME: "Echo", CONF_API_KEY: "k"},
        options={CONF_MODEL: "whisper-1", CONF_DROP_PROMPT_ECHO: True},
    )
    entry.add_to_hass(hass)

    result = await hass.config_entries.options.async_init(entry.entry_id)

    marker, _ = get_field(result, CONF_DROP_PROMPT_ECHO)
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
        assert step["data"][CONF_DROP_PROMPT_ECHO]
        assert step["data_description"][CONF_DROP_PROMPT_ECHO]
