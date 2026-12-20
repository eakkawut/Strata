"""The engine log's line head (engine/include/strata/core/log_line.hpp): an engine line begins with when it was written and,
inside a request, the request's id - `2026-12-20 08:15:03.123 [9f2c4e1a0b7d] strata serve: ...`.  A reader that looks at how a
line starts (`strata mtp: `, `strata generate: `) looks past the head with engine_line()."""
from __future__ import annotations

import re

# the time, then the request id in brackets when there is one (STRATA_LOG_PREFIX=0 and older engines: no head at all)
ENGINE_LINE_HEAD = r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} (?:\[[A-Za-z0-9._:-]{1,40}\] )?"
_HEAD = re.compile("^" + ENGINE_LINE_HEAD)


def engine_line(line: str) -> str:
    """The line without its head (and its surrounding whitespace): what an engine without the head would have written."""
    return _HEAD.sub("", str(line).strip(), count=1)
