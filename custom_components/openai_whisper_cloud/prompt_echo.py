"""Recognize a transcript that only reads the prompt back.

Some models answer audio without clear speech with the prompt itself. With a
list of names as the prompt, that list then looks like something the user
said. This compares the two item by item; it cannot recognize any other kind
of made-up text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Final

# Commas (also the fullwidth U+FF0C and the ideographic U+3001), semicolons,
# colons and line breaks separate the items of a list.
_SEPARATORS: Final = re.compile(r"[,\uff0c\u3001;:\n]")


def _key(text: str) -> str:
    """Reduce text to its letters and digits, ignoring case."""
    return "".join(filter(str.isalnum, text.casefold()))


def _keys(items: Iterable[str]) -> list[str]:
    """Return the comparable form of every item that has any content."""
    return [key for item in items if (key := _key(item))]


def is_prompt_echo(transcript: str, prompt: str) -> bool:
    """Return whether the transcript reads the prompt back.

    It does when three items in a row match three items in a row from the
    prompt, and the transcript starts with an item from the prompt. An echo
    starts with a name, while a command starts with other words.
    """
    names = _keys(_SEPARATORS.split(prompt))
    # With fewer than three items on either side there is nothing to match.
    runs = set(zip(names, names[1:], names[2:], strict=False))
    items = [item for item in _SEPARATORS.split(transcript) if _key(item)]
    if not items:
        return False
    # Models may put "the" before the first name, but it can also be part of
    # a name, so try the first item both as heard and without it.
    readings = [items]
    words = items[0].split()
    if _key(words[0]) == "the":
        readings.append([" ".join(words[1:]), *items[1:]])
    return any(
        heard[0] in names
        and not runs.isdisjoint(zip(heard, heard[1:], heard[2:], strict=False))
        for heard in map(_keys, readings)
        if heard
    )
