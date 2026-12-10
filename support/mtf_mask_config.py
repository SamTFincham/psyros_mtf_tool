"""Versioned, image-independent MTF mask configuration files."""

from dataclasses import asdict, fields
import json
import math
import os
from pathlib import Path
import tempfile

from support.mtf_mask import MaskSettings

DEFAULT_MASK_FILE = "default_mtf_mask.json"
CONFIG_FORMAT = "z-stack-explorer-mtf-mask"
CONFIG_VERSION = 1


def config_document(settings):
    """Validate all values, including JSON's distinct boolean/string types."""
    values = asdict(settings)
    for key, value in values.items():
        try:
            finite = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"{key} must be a finite number.")
    settings.validate()
    return {"format": CONFIG_FORMAT, "version": CONFIG_VERSION, "settings": values}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}.")
        result[key] = value
    return result


def load_mask_config(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        document = json.load(stream, object_pairs_hook=_unique_keys)
    if not isinstance(document, dict) or set(document) != {"format", "version", "settings"}:
        raise ValueError("Expected an MTF mask config with format, version and settings.")
    if document["format"] != CONFIG_FORMAT:
        raise ValueError("This is not an MTF mask configuration.")
    if type(document["version"]) is not int or document["version"] != CONFIG_VERSION:
        raise ValueError(f"Unsupported mask config version: {document['version']}.")
    values = document["settings"]
    expected = {field.name for field in fields(MaskSettings)}
    if not isinstance(values, dict) or set(values) != expected:
        raise ValueError("Mask settings must contain exactly: " + ", ".join(sorted(expected)) + ".")
    settings = MaskSettings(**values)
    config_document(settings)
    return settings


def save_mask_config(path, settings):
    """Validate before writing; replace the destination only after a full write."""
    text = json.dumps(config_document(settings), indent=2, sort_keys=True, allow_nan=False) + "\n"
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        raise ValueError("Choose a .json filename for the mask configuration.")
    # On failure retain the temporary file as well as the original destination.
    # This avoids destroying an existing preset on a partial write or replace error.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                     prefix=".mask-", suffix=".tmp", delete=False,
                                     dir=destination.parent) as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = stream.name
    os.replace(temporary, destination)
