"""
This module checks that rook reports a tester that raises as a failed test
and still runs the remaining tests.
"""
import os
import subprocess
import sys
import tempfile

my_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(os.path.dirname(my_dir))

TESTER = """
from Tester import Tester

class Raises(Tester):
  def run(self, data):
    raise ValueError("broken tester")
"""

TESTS = """[Tests]
  [./raises]
    type = 'Raises'
  [../]
  [./okay]
    type = 'GenericExecutable'
    executable = 'python'
    parameters = 'okay.py'
  [../]
[]
"""

with tempfile.TemporaryDirectory() as work_dir:
  for name, text in (("testers/Raises.py", TESTER), ("cases/tests", TESTS), ("cases/okay.py", "print('okay')\n")):
    path = os.path.join(work_dir, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as out_file:
      out_file.write(text)
  run = subprocess.run([sys.executable, os.path.join(base_dir, "rook", "main.py"), "--no-color",
                        "--testers-dir", os.path.join(work_dir, "testers"),
                        "--test-dir", os.path.join(work_dir, "cases")],
                       cwd=work_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True)
  with open(os.path.join(work_dir, "test_report.csv")) as report_file:
    report = report_file.read()

checks = {"one passed": "PASSED: 1" in run.stdout,
          "one failed": "FAILED: 1" in run.stdout,
          "message shown": "Tester raised ValueError: broken tester" in run.stdout,
          "exit code": run.returncode == 1,
          "report": "Fail" in report and "Success" in report}
failed = [name for name, okay in checks.items() if not okay]
if failed:
  print(run.stdout)
  print(report)
  print("Failed checks:", failed)
sys.exit(len(failed))
