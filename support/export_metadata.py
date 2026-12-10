"""Adapt shared TIFF records to MTF Tool's display and export workflows."""

from copy import deepcopy


EXPORT_CONTEXT_KEY = "mtf_tool_export"
LEGACY_EXPORT_CONTEXT_KEY = "z_stack_explorer_export"


def filename_context(metadata, decoded):
    """Retain filename-only fields after a derivative filename stops decoding."""

    if decoded:
        return deepcopy(decoded)
    context = metadata.get(EXPORT_CONTEXT_KEY, metadata.get(LEGACY_EXPORT_CONTEXT_KEY, {}))
    if not isinstance(context, dict):
        context = {}
    decoded = (context.get("source_filename_metadata", {}) or
               metadata.get("source_filename_metadata", {}))
    return deepcopy(decoded) if isinstance(decoded, dict) else {}


def file_slice_records(result):
    """Keep page records separate from the historical first-page summary."""

    if not (len(result.images) == len(result.page_metadata) == len(result.page_indices)):
        raise ValueError("TIFF page records do not match the loaded images.")
    return tuple({
        "source_file_name": result.file_name,
        "source_file_path": result.file_path,
        "source_page_index": page_index,
        "source_metadata": deepcopy(metadata),
        "source_filename_metadata": filename_context(metadata, result.filename_metadata),
    } for page_index, metadata in zip(result.page_indices, result.page_metadata))


def attach_export_context(metadata, context):
    """Add processing provenance without replacing acquisition fields."""

    result = deepcopy(metadata)
    context = deepcopy(context)
    if EXPORT_CONTEXT_KEY in result:
        context["previous_export"] = result[EXPORT_CONTEXT_KEY]
    result[EXPORT_CONTEXT_KEY] = context
    return result


def _nested(metadata, *keys):
    value = metadata
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def measurement(record, name):
    """Read the selected page, respecting explicit V4 null measurements."""

    metadata = record.get("source_metadata", {})
    if metadata.get("metadata_schema_version") == 4:
        value = (_nested(metadata, "position_um", "z") if name == "z"
                 else metadata.get("exposure_time_ms"))
        if value is None and metadata.get("image_role") == "composite":
            key = "z_um_by_chunk" if name == "z" else "exposure_time_ms_by_chunk"
            grid = _nested(metadata, "stitching", key) or []
            if len({cell for row in grid for cell in row}) > 1:
                return "mixed"
        return value
    keys = (("z_position_um",) if name == "z" else
            ("exposure_ms", "exposure_time_ms", "exposure_time"))
    for source in (record, metadata):
        for key in keys:
            if key in source:
                return source[key]
    return None


def format_measurement(value, unit):
    if value is None:
        return "unavailable"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:g} {unit}"
    return str(value)


def detail_fields(record):
    """Expose V4 nested fields and historical flat fields without mixing them."""

    metadata = record.get("source_metadata", {})
    fields = {}
    if metadata.get("metadata_schema_version") == 4:
        keys = ("metadata_schema_version", "image_role", "captured_at_utc",
                "machine_id", "software", "assay", "scan", "position_um",
                "exposure_time_ms", "binning", "gain", "temperature_c",
                "illumination", "stitching")
        for key in keys:
            if key not in metadata:
                continue
            value = metadata[key]
            if isinstance(value, dict):
                fields.update((f"{key}.{child}", item if item is not None else "unavailable")
                              for child, item in value.items())
            else:
                fields[key] = value if value is not None else "unavailable"
        fields["position_um.z"] = measurement(record, "z")
        fields["exposure_time_ms"] = measurement(record, "exposure")
    else:
        keys = ("metadata_schema_version", "experiment", "batch", "mach", "cart",
                "well", "region", "conc", "timestamp", "date", "time", "image_role",
                "scan_group_id", "scan_segment_name", "z_position_um", "exposure_ms",
                "exposure_time", "exposure_time_ms")
        fields.update((key, metadata[key]) for key in keys if key in metadata)
    if "filename_metadata_conflicts" in metadata:
        fields["filename_metadata_conflicts"] = metadata["filename_metadata_conflicts"]
    fields.update((f"filename.{key}", value) for key, value in
                  record.get("source_filename_metadata", {}).items())
    return {key: value if value is not None else "unavailable"
            for key, value in fields.items()}
