# Copyright 2017 Battelle Energy Alliance, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
  Converts genetic-algorithm inputs written for RAVEN before the GA refactor to the current syntax.
  The conversion itself lives in ravenframework/utils/gaInputConversion.py, so that RAVEN's
  convertOldInputs option uses the same code; see that module for what is converted and reported.

  Usage:
    python scripts/conversionScripts/toMultiObjectiveGA.py input1.xml input2.xml ...
    python scripts/conversionScripts/toMultiObjectiveGA.py --check input1.xml ...   (report only, write nothing)
"""
import os
import sys

# Load only the conversion module, not the ravenframework package (whose __init__ needs the full
# RAVEN library stack), so this script still runs with a plain Python, as before.
_UTILS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       '..', '..', 'ravenframework', 'utils'))
sys.path.insert(0, _UTILS)
import gaInputConversion  # pylint: disable=wrong-import-position

convert = gaInputConversion.convert
convertText = gaInputConversion.convertText
review = gaInputConversion.review
main = gaInputConversion.main

if __name__ == '__main__':
  sys.exit(main(sys.argv))
