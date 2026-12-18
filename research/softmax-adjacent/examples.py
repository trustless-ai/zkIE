#!/usr/bin/env python3
import json,sys
from pathlib import Path
best={}
for name in sys.argv[2:]:
 for line in Path(name).read_text().splitlines():
  a=json.loads(line);key=(a["split"],a["case"],a["layer"],a["bits"],a["kind"])
  if key not in best or abs(a["jump"])>abs(best[key]["jump"]):best[key]=a
Path(sys.argv[1]).write_text("".join(json.dumps(best[k])+"\n" for k in sorted(best)))
print("retained representative failures",len(best))
