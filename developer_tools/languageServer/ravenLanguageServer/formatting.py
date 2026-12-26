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
  Re-indent a RAVEN deck without changing what it says.

  Only the whitespace between lines changes: every line is stripped and re-indented by its element depth.
  Comments, text, attribute order and quoting stay as written, and multi-line text and comments keep their
  inner lines. A formatted deck must parse to the same tree; if it would not, nothing is returned.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import re
import xml.etree.ElementTree as ET

_TOKEN = re.compile(r'<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|<!.*?>|</?[^>]*>|[^<]+', re.S)

def _depthChange(token):
  """
    (before, after) depth change of a token.
    @ In, token, str
    @ Out, change, tuple(int, int)
  """
  if token.startswith('</'):
    return (-1, 0)
  if token.startswith(('<!', '<?')) or token.endswith('/>'):
    return (0, 0)
  if token.startswith('<'):
    return (0, 1)
  return (0, 0)

def formatXML(text, indent='  '):
  """
    The re-indented text, or None when the result would not parse to the same tree.
    @ In, text, str
    @ In, indent, str, optional, one level
    @ Out, formatted, str or None
  """
  try:
    before = ET.fromstring(text)
  except ET.ParseError:
    return None
  out, depth = [], 0
  for raw in text.split('\n'):
    line = raw.strip()
    if not line:
      out.append('')
      continue
    tokens = _TOKEN.findall(line)
    # a line that starts by closing a tag is indented at the closed level
    lead = depth + (_depthChange(tokens[0])[0] if tokens else 0)
    out.append(indent * max(lead, 0) + line)
    for token in tokens:
      b, a = _depthChange(token)
      depth += b + a
  formatted = '\n'.join(out).rstrip('\n') + '\n'
  try:
    after = ET.fromstring(formatted)
  except ET.ParseError:
    return None
  if _signature(before) != _signature(after):
    return None
  return formatted

def _signature(element):
  """
    Structure + attributes + stripped text, to prove formatting changed only whitespace.
    @ In, element, ET.Element
    @ Out, sig, tuple
  """
  return (element.tag, tuple(sorted(element.attrib.items())), (element.text or '').strip(),
          tuple(_signature(c) for c in element), (element.tail or '').strip())
