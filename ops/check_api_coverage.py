#!/usr/bin/env python3
"""Host-only public API test coverage auditor for Aurex.

Scans include/aurex/graph.hpp (GraphBuilder methods) and include/aurex/ops*.hpp
(public eager operator APIs) and checks direct test references across tests/test_*.cpp.
Uses only Python 3 standard library so it runs on Windows and Linux without GPU.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

GRAPH_METHOD_RE = re.compile(
    r"^\s+(?:TensorId|void|ExecutableGraph)\s+([a-z][a-z0-9_]*)\s*\(",
    re.MULTILINE,
)
EAGER_OP_RE = re.compile(
    r"^(?:inline\s+)?(?:constexpr\s+)?(?:void|sycl::event|size_t|int|int32_t|int64_t|uint32_t|bool|float|std::[A-Za-z0-9_:<>]+)\s+([a-z][a-z0-9_]*)\s*\(",
    re.MULTILINE,
)
IGNORED_GRAPH_METHODS = {
    "bind_external",
    "alloc_virtual_1d",
    "alloc_virtual_2d",
    "alloc_virtual_3d",
    "alloc_virtual_4d",
    "compile",
}


def extract_graph_builder_methods(graph_hpp: pathlib.Path) -> list[str]:
    text = graph_hpp.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"class\s+GraphBuilder\s*\{(.*?)\n\s*private:", text, re.S)
    if not m:
        return []
    public_sec = m.group(1)
    seen: set[str] = set()
    methods: list[str] = []
    for mm in GRAPH_METHOD_RE.finditer(public_sec):
        name = mm.group(1)
        if name not in IGNORED_GRAPH_METHODS and name not in seen:
            seen.add(name)
            methods.append(name)
    return sorted(methods)


def extract_public_eager_ops(include_dir: pathlib.Path) -> list[str]:
    seen: set[str] = set()
    ops: list[str] = []
    for hdr in sorted(include_dir.glob("ops*.hpp")):
        text = hdr.read_text(encoding="utf-8", errors="ignore")
        cut = re.search(r"\bnamespace\s+(?:l0|detail)\s*\{", text)
        top = text[: cut.start()] if cut else text
        for mm in EAGER_OP_RE.finditer(top):
            name = mm.group(1)
            if name not in seen:
                seen.add(name)
                ops.append(name)
    return sorted(ops)


def analyze_coverage(root: pathlib.Path) -> dict:
    inc_dir = root / "include" / "aurex"
    tests_dir = root / "tests"
    test_corpus = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in sorted(tests_dir.glob("test_*.cpp"))
    )

    graph_methods = extract_graph_builder_methods(inc_dir / "graph.hpp")
    eager_ops = extract_public_eager_ops(inc_dir)

    covered_graph = [m for m in graph_methods if re.search(rf"\.{re.escape(m)}\s*\(", test_corpus)]
    uncovered_graph = [m for m in graph_methods if m not in set(covered_graph)]

    covered_eager = [op for op in eager_ops if re.search(rf"\b{re.escape(op)}\s*\(", test_corpus)]
    uncovered_eager = [op for op in eager_ops if op not in set(covered_eager)]

    g_pct = (100.0 * len(covered_graph) / len(graph_methods)) if graph_methods else 100.0
    e_pct = (100.0 * len(covered_eager) / len(eager_ops)) if eager_ops else 100.0
    tot = len(graph_methods) + len(eager_ops)
    tot_cov = len(covered_graph) + len(covered_eager)
    overall_pct = (100.0 * tot_cov / tot) if tot else 100.0

    return {
        "graph_total": len(graph_methods),
        "graph_covered": len(covered_graph),
        "graph_pct": round(g_pct, 2),
        "graph_uncovered": uncovered_graph,
        "eager_total": len(eager_ops),
        "eager_covered": len(covered_eager),
        "eager_pct": round(e_pct, 2),
        "eager_uncovered": uncovered_eager,
        "overall_total": tot,
        "overall_covered": tot_cov,
        "overall_pct": round(overall_pct, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Aurex public API test coverage.")
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    parser.add_argument("--min-graph-pct", type=float, default=0.0)
    parser.add_argument("--min-eager-pct", type=float, default=0.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    rep = analyze_coverage(args.root)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(
            f"Aurex public API coverage: overall {rep['overall_covered']}/{rep['overall_total']} "
            f"({rep['overall_pct']:.1f}%) | GraphBuilder {rep['graph_covered']}/{rep['graph_total']} "
            f"({rep['graph_pct']:.1f}%) | Eager ops {rep['eager_covered']}/{rep['eager_total']} "
            f"({rep['eager_pct']:.1f}%)"
        )

    ok = True
    if rep["graph_pct"] < args.min_graph_pct:
        print(f"FAIL: GraphBuilder coverage {rep['graph_pct']:.2f}% < {args.min_graph_pct:.2f}%", file=sys.stderr)
        ok = False
    if rep["eager_pct"] < args.min_eager_pct:
        print(f"FAIL: Eager op coverage {rep['eager_pct']:.2f}% < {args.min_eager_pct:.2f}%", file=sys.stderr)
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
