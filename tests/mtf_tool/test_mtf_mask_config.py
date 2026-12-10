"""Mask files and startup defaults, including failures that must preserve state."""

from dataclasses import replace
import json

import numpy as np
import pytest

from support.mtf_mask import MaskSettings
from app import MTF_CONFIG_DIR
from support.mtf_mask_config import (
    DEFAULT_MASK_FILE, config_document, load_mask_config, save_mask_config,
)
from test_mtf_mask_view import view  # noqa: F401


@pytest.fixture
def settings():
    return MaskSettings(.11924764148611074, 2, 3, 44, 88, 5, .7, 50, 123.25, 124.5)


def test_editable_startup_default_loads_without_changing_the_file():
    path = MTF_CONFIG_DIR / DEFAULT_MASK_FILE
    before = path.read_bytes()
    settings = load_mask_config(path)
    assert config_document(settings) == json.loads(before)
    assert path.read_bytes() == before


def test_json_round_trip_including_subpixel_alignment(tmp_path, settings):
    path = tmp_path / 'target_µm.json'
    save_mask_config(path, settings)
    assert load_mask_config(path) == settings
    assert json.loads(path.read_text(encoding='utf-8')) == config_document(settings)
    assert not list(tmp_path.glob('.mask-*.tmp'))


@pytest.mark.parametrize('change', [
    {'format': 'stitch-settings'}, {'version': 2}, {'version': True},
    {'settings': None}, {'settings': {'rows': 1}}, {'extra': 1},
])
def test_bad_documents_rejected(tmp_path, settings, change):
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps({**config_document(settings), **change}), encoding='utf-8')
    with pytest.raises(ValueError):
        load_mask_config(path)


@pytest.mark.parametrize('key,value', [
    ('sampling_um', '0.12'), ('sampling_um', True), ('sampling_um', float('nan')),
    ('sampling_um', None), ('sampling_um', 0), ('angle_deg', float('inf')),
    ('rows', 1.0), ('columns', False), ('x', '100'), ('coverage', 70),
    ('x', 10 ** 1000),
])
def test_invalid_field_types_and_values_rejected(tmp_path, settings, key, value):
    document = config_document(settings)
    document['settings'][key] = value
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(document), encoding='utf-8')
    with pytest.raises(ValueError):
        load_mask_config(path)


@pytest.mark.parametrize('text', ['not JSON', '[]', '{"version":1,"version":2}',
                                 '{"threshold":2.5,"nrows":1}'])
def test_malformed_duplicate_or_stitching_json_rejected(tmp_path, text):
    path = tmp_path / 'invalid.json'
    path.write_text(text, encoding='utf-8')
    with pytest.raises(ValueError):
        load_mask_config(path)


def test_failed_write_keeps_existing_preset(tmp_path, settings, monkeypatch):
    path = tmp_path / 'existing.json'
    path.write_text('existing preset', encoding='utf-8')
    def fail(*args):
        raise PermissionError('destination unavailable')
    monkeypatch.setattr('support.mtf_mask_config.os.replace', fail)
    with pytest.raises(PermissionError):
        save_mask_config(path, settings)
    assert path.read_text() == 'existing preset'
    assert len(list(tmp_path.glob('.mask-*.tmp'))) == 1


def test_invalid_values_or_non_json_path_do_not_overwrite(tmp_path, settings):
    path = tmp_path / 'source.tiff'
    path.write_bytes(b'unchanged')
    with pytest.raises(ValueError):
        save_mask_config(path, settings)
    with pytest.raises(ValueError):
        save_mask_config(path.with_suffix('.json'), replace(settings, sampling_um=-1))
    assert path.read_bytes() == b'unchanged'
    assert not list(tmp_path.glob('*.json'))


@pytest.fixture
def dialogs(view, tmp_path, monkeypatch):
    view.config_dir = tmp_path
    view.winfo_toplevel = lambda: None
    view.check_export_path = lambda path: None
    path = tmp_path / 'selected.json'
    errors = []
    monkeypatch.setattr('support.mtf_mask_gui.filedialog.askopenfilename', lambda **kw: str(path))
    monkeypatch.setattr('support.mtf_mask_gui.filedialog.asksaveasfilename', lambda **kw: str(path))
    monkeypatch.setattr('support.mtf_mask_gui.messagebox.showerror', lambda *a, **kw: errors.append(a))
    return path, errors


def test_save_reads_focused_field_and_does_not_change_boot_default(view, dialogs):
    path, errors = dialogs
    default = path.parent / DEFAULT_MASK_FILE
    save_mask_config(default, view.mask_state.settings)
    before = default.read_bytes()
    view.fields['x'].set('123.75')
    view.save_config()
    assert not errors
    assert load_mask_config(path).x == 123.75
    assert default.read_bytes() == before


def test_bad_config_and_bad_visible_field_retain_state_and_file(view, dialogs):
    path, errors = dialogs
    path.write_text('bad JSON', encoding='utf-8')
    squares = view.mask_state.squares
    values = {key: value.get() for key, value in view.fields.items()}
    view.load_config()
    assert errors and view.mask_state.squares is squares
    assert {key: value.get() for key, value in view.fields.items()} == values
    view.fields['sampling_um'].set('-1')
    view.save_config()
    assert len(errors) == 2
    assert path.read_text() == 'bad JSON'


def test_load_applies_all_values_without_clipping(view, dialogs, settings):
    path, errors = dialogs
    settings = replace(settings, x=-100)
    save_mask_config(path, settings)
    view.load_config()
    assert not errors
    assert view.mask_state.settings == settings
    assert view.fields['coverage'].get() == '70.0'
    assert view.mask_state.squares[0].regions[0].bounds[0] < -100


def test_load_before_image_applies_alignment_on_first_source(view, dialogs, settings):
    path, errors = dialogs
    view.show_slice(None, None)
    save_mask_config(path, settings)
    view.load_config()
    assert view.mask_state.settings is None
    assert view._preserve_position_next_source
    view.show_slice(np.zeros((900, 1500), np.uint8), 'new-stack')
    assert not errors
    assert view.mask_state.settings == settings
    view.show_slice(np.zeros((900, 1500), np.uint8), 'different-stack')
    assert view.mask_state.settings is None


def test_startup_uses_external_default_even_from_other_cwd(view, tmp_path, settings, monkeypatch):
    view.show_slice(None, None)
    view.config_dir = tmp_path / 'config'
    view.config_dir.mkdir()
    path = view.config_dir / DEFAULT_MASK_FILE
    save_mask_config(path, settings)
    monkeypatch.chdir(tmp_path)
    view.load_startup_config()
    assert view._read_settings() == settings
    assert view._preserve_position_next_source
    save_mask_config(path, replace(settings, pitch_um=90))
    view.load_startup_config()
    assert view._read_settings().pitch_um == 90


@pytest.mark.parametrize('contents', [None, 'invalid'])
def test_missing_or_bad_startup_default_is_reported(view, tmp_path, contents):
    view.config_dir = tmp_path
    if contents is not None:
        (tmp_path / DEFAULT_MASK_FILE).write_text(contents, encoding='utf-8')
    squares = view.mask_state.squares
    view.load_startup_config()
    assert 'Could not load default_mtf_mask.json' in view.message.get()
    assert view.mask_state.squares is squares
