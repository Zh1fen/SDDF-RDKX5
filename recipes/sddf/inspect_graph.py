"""Summarize the node table printed by OpenExplorer X5 v1.2.8."""
import argparse
from collections import Counter
import json
from pathlib import Path


def inspect(log):
    nodes = Counter()
    convolutions = Counter()
    groups = set()
    cpu = []
    cosines = []
    for line in log.splitlines():
        row = line.split()
        if len(row) < 3:
            continue
        if row[1] == "CPU":
            cpu.append(row[0])
        if row[1] != "BPU" or not row[2].startswith("id("):
            continue
        name, _, group, op, cosine, _, dtype = row
        groups.add(group)
        nodes[dtype] += 1
        if "Conv" in op:
            convolutions[dtype] += 1
        if cosine != "--":
            cosines.append(float(cosine))
    if len(groups) != 1 or cpu or not cosines:
        raise ValueError(f"Expected one BPU subgraph. Got {sorted(groups)}, CPU nodes {cpu}, "
                         f"{len(cosines)} cosine values")
    return {
        "bpu_subgraphs": len(groups), "cpu_nodes": len(cpu), "bpu_nodes": dict(nodes),
        "convolutions": dict(convolutions), "cosines": len(cosines),
        "cosines_below_0_95": sum(value < 0.95 for value in cosines),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.log.read_text()), indent=2))
