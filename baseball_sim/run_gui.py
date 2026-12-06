"""Launch the bbsim GUI:  python run_gui.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bbsim.gui.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
