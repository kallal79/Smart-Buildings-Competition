"""List code cells of notebooks: index, length, first line, and the submission class if any."""
import json
import re
import sys

for path in sys.argv[1:]:
    nb = json.load(open(path, encoding="utf-8"))
    print("==", path.split("\\")[-1].split("/")[-1])
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        first = next((l for l in src.splitlines() if l.strip()), "")[:90]
        sub = re.findall(r"class (\w+)\(([^)]*smart_buildings_inference_server\.Policy[^)]*)\)", src)
        server = "InferenceServer(" in src
        print(f"  cell {i:2d} {len(src):7d} chars  {'[SERVER] ' if server else ''}{sub if sub else ''} {first}")
