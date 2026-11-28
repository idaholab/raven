"""
  Entry point: python -m ravenLanguageServer (LSP over stdio).

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import sys

try:
  import pygls        # noqa: F401  (checked first so a missing install gives one clear message)
  import lsprotocol   # noqa: F401
except ImportError:
  sys.stderr.write(
    'RAVEN language server: the Python package "pygls" is not installed in the RAVEN environment\n'
    '  (%s).\n'
    'Install it with either:\n'
    '  %s -m pip install "pygls>=1.3,<2"\n'
    '  scripts/establish_conda_env.sh --install --optional   (installs all optional RAVEN libraries)\n'
    % (sys.prefix, sys.executable))
  sys.exit(3)

if '--check' in sys.argv:          # used by editors before starting: the environment has what the server needs
  sys.stdout.write('ok\n')
  sys.exit(0)

from .server import main

main()
