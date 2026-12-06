import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("BBSIM_HOME", tempfile.mkdtemp(prefix="bbsim_test_"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
