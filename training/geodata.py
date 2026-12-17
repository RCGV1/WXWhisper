from zipfile import ZipFile
import json, gzip

rows = []
with ZipFile("US.zip").open("US.txt") as f:
    for l in f:
        t = l.decode().split("\t")
        if t[7] not in ("PPL", "PPLA", "PPLA2", "PPLA3", "PPLC", "ADM2"):
            continue
        rows.append(
            [
                t[2],
                round(float(t[4]), 3),
                round(float(t[5]), 3),
                t[10],
                int(t[14] or 0),
                int(t[7] == "ADM2"),
            ]
        )
print(len(rows))
json.dump(rows, gzip.open("places.json.gz", "wt"), separators=(",", ":"))
