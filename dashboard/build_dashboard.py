"""Build offline reporting HTML from the measured result artifacts."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def rows(name):
    return [{k:v if k in ("model","regime") else float(v) for k,v in r.items()}
            for r in csv.DictReader((ROOT/"results"/name).open())]
scenes=json.loads((ROOT/"results/scenarios.json").read_text())
# Round for visual display only; raw full-precision values remain in results/.
for s in scenes:
    for k in ("prediction","observed","latent","lower","upper","baseline"):
        s[k]=[round(x,5) for x in s[k]]
data=json.dumps({"metrics":rows("metrics.csv"),"uncertainty":rows("uncertainty.csv"),"scenarios":scenes},separators=(",",":"))
html=(ROOT/"dashboard/template.html").read_text().replace("__RESEARCH_DATA__",data)
(ROOT/"dashboard/index.html").write_text(html)
