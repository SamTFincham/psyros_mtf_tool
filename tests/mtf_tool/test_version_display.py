"""Version display checks for MTF Tool.

Author: Sam Fincham
Created: 2026-07-16
Last Modified: 2026-12-10
"""

from app import ALGORITHM_VERSION, APP_VERSION, ROOT_TITLE


def test_root_title_displays_app_and_algorithm_versions():
    """Check the window title includes the app and shared algorithm versions."""

    assert APP_VERSION == "0.1.0"
    assert ALGORITHM_VERSION == "1.8.0"
    assert ROOT_TITLE == (
        "MTF Tool v0.1.0 (psyros-algorithms v1.8.0)"
    )
