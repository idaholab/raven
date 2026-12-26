"""Make ravenLanguageServer and RAVEN importable however pytest is launched (directly or by rook)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.dirname(HERE)
RAVEN_ROOT = os.path.abspath(os.path.join(SERVER_DIR, '..', '..'))
for path in (SERVER_DIR, RAVEN_ROOT):
  if path not in sys.path:
    sys.path.insert(0, path)
os.environ.setdefault('RAVEN_ROOT', RAVEN_ROOT)
os.environ.setdefault('MPLBACKEND', 'Agg')
