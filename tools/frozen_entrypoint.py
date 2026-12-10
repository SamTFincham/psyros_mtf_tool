"""Launch the packaged application or its explicit, noninteractive smoke check.

Author: Sam Fincham
Created: 2026-09-14
Last Modified: 2026-12-10
"""

import json
from pathlib import Path
import sys
import traceback


def main():
    """Report package import failures without opening an error dialog."""

    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        report_path = Path(sys.argv[2]).resolve()
        try:
            from support.package_check import check_package

            report = check_package(report_path.parent)
            exit_code = 0
        except Exception:
            report = {"passed": False, "error": traceback.format_exc()}
            exit_code = 1
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return exit_code

    from app import run_app

    run_app()
    return 0


if __name__ == "__main__":
    sys.exit(main())
