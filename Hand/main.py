"""Palm Control — entry point.

Launch the desktop application::

    python main.py

Requires Windows, Python 3.10–3.12 and the packages in requirements.txt.
"""
from __future__ import annotations

import os
import sys

# Make sibling modules importable no matter where the app is launched from.
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)


def main() -> int:
    from PySide6.QtWidgets import QApplication

    import theme
    from dashboard import MainWindow
    from settings import APP_NAME, APP_VERSION, Settings

    # Crisp rendering on high-DPI Windows displays.
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName("PalmControl")
    theme.apply_palette(app)
    app.setStyleSheet(theme.STYLESHEET)
    app.setWindowIcon(theme.make_app_icon())

    settings = Settings()
    window = MainWindow(settings)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
