"""Manual startup smoke test for the MTF Tool GUI.

Author: Sam Fincham
Created: Unknown
Last Modified: 2026-12-10
"""

from app import MtfToolApp


def main():
    """Start MTF Tool briefly and close it after the GUI loop starts."""

    app = MtfToolApp()
    app.root.after(100, app.on_close)
    app.run()
    print("MTF Tool startup smoke test passed.")


if __name__ == "__main__":
    main()
