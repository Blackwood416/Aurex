#!/usr/bin/env python3
"""Host-only public API test coverage auditor for Aurex.

Scans include/aurex/graph.hpp (GraphBuilder methods) and include/aurex/ops*.hpp
(public eager operator APIs and namespace l0 emitters) and checks direct test
references across tests/test_*.cpp after stripping C++ comments.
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
L0_OP_RE = re.compile(
    r"^\s*(?:inline\s+)?(?:constexpr\s+)?(?:void|sycl::event|size_t|int|int32_t|int64_t|uint32_t|bool|float|std::[A-Za-z0-9_:<>]+)\s+([a-z][a-z0-9_]*)\s*\(",
    re.MULTILINE,
)
CPP_COMMENT_OR_LITERAL_RE = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
    re.DOTALL,
)
IGNORED_GRAPH_METHODS = {
    "bind_external",
    "alloc_virtual_1d",
    "alloc_virtual_2d",
    "alloc_virtual_3d",
    "alloc_virtual_4d",
    "compile",
}


def strip_cpp_comments(text: str) -> str:
    """Strip C++ // line comments and /* ... */ block comments while preserving literals."""

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith("//"):
            return ""
        if token.startswith("/*"):
            return "\n" * token.count("\n")
        return token

    return CPP_COMMENT_OR_LITERAL_RE.sub(_replace, text)


def _extract_brace_block(text: str, open_brace_end: int) -> str:
    """Return the substring inside a brace-delimited block starting after '{'."""
    depth = 1
    pos = open_brace_end
    n = len(text)
    while pos < n and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    return text[open_brace_end : pos - 1] if depth == 0 else text[open_brace_end:]


def extract_graph_builder_methods(graph_hpp: pathlib.Path) -> list[str]:
    text = strip_cpp_comments(graph_hpp.read_text(encoding="utf-8", errors="ignore"))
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
        text = strip_cpp_comments(hdr.read_text(encoding="utf-8", errors="ignore"))
        cut = re.search(r"\bnamespace\s+(?:l0|detail)\s*\{", text)
        top = text[: cut.start()] if cut else text
        for mm in EAGER_OP_RE.finditer(top):
            name = mm.group(1)
            if name not in seen:
                seen.add(name)
                ops.append(name)
    return sorted(ops)


def extract_public_l0_ops(include_dir: pathlib.Path) -> list[str]:
    seen: set[str] = set()
    ops: list[str] = []
    for hdr in sorted(include_dir.glob("ops*.hpp")):
        text = strip_cpp_comments(hdr.read_text(encoding="utf-8", errors="ignore"))
        for ns_match in re.finditer(r"\bnamespace\s+l0\s*\{", text):
            body = _extract_brace_block(text, ns_match.end())
            for mm in L0_OP_RE.finditer(body):
                name = mm.group(1)
                if name not in seen:
                    seen.add(name)
                    ops.append(name)
    return sorted(ops)


def _has_free_function_call(symbol: str, corpus: str) -> bool:
    """Match free-function or namespace-qualified calls, excluding .op(, ->op(, and identifier prefixes."""
    pattern = rf"(?<![.\w])(?<!->){re.escape(symbol)}\s*\("
    return re.search(pattern, corpus) is not None


def analyze_coverage(root: pathlib.Path) -> dict:
    inc_dir = root / "include" / "aurex"
    tests_dir = root / "tests"
    raw_corpus = "\n".join(
        strip_cpp_comments(p.read_text(encoding="utf-8", errors="ignore"))
        for p in sorted(tests_dir.glob("test_*.cpp"))
    )
    # Collapse whitespace immediately after '.' or '->' so 'gb. op(' is also treated as a member call.
    test_corpus = re.sub(r"(\.|->)[ \t]+", r"\1", raw_corpus)

    graph_methods = extract_graph_builder_methods(inc_dir / "graph.hpp")
    eager_ops = extract_public_eager_ops(inc_dir)
    l0_ops = extract_public_l0_ops(inc_dir)

    covered_graph = [m for m in graph_methods if re.search(rf"\.{re.escape(m)}\s*\(", test_corpus)]
    uncovered_graph = [m for m in graph_methods if m not in set(covered_graph)]

    covered_eager = [op for op in eager_ops if _has_free_function_call(op, test_corpus)]
    uncovered_eager = [op for op in eager_ops if op not in set(covered_eager)]

    covered_l0 = [op for op in l0_ops if _has_free_function_call(op, test_corpus)]
    uncovered_l0 = [op for op in l0_ops if op not in set(covered_l0)]

    g_pct = (100.0 * len(covered_graph) / len(graph_methods)) if graph_methods else 100.0
    e_pct = (100.0 * len(covered_eager) / len(eager_ops)) if eager_ops else 100.0
    l0_pct = (100.0 * len(covered_l0) / len(l0_ops)) if l0_ops else 100.0
    tot = len(graph_methods) + len(eager_ops) + len(l0_ops)
    tot_cov = len(covered_graph) + len(covered_eager) + len(covered_l0)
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
        "l0_total": len(l0_ops),
        "l0_covered": len(covered_l0),
        "l0_pct": round(l0_pct, 2),
        "l0_uncovered": uncovered_l0,
        "overall_total": tot,
        "overall_covered": tot_cov,
        "overall_pct": round(overall_pct, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Aurex public API test coverage.")
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    parser.add_argument("--min-graph-pct", type=float, default=0.0)
    parser.add_argument("--min-eager-pct", type=float, default=0.0)
    parser.add_argument("--min-l0-pct", type=float, default=0.0)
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
            f"({rep['eager_pct']:.1f}%) | L0 ops {rep['l0_covered']}/{rep['l0_total']} "
            f"({rep['l0_pct']:.1f}%)"
        )

    ok = True
    if rep["graph_pct"] < args.min_graph_pct:
        print(f"FAIL: GraphBuilder coverage {rep['graph_pct']:.2f}% < {args.min_graph_pct:.2f}%", file=sys.stderr)
        ok = False
    if rep["eager_pct"] < args.min_eager_pct:
        print(f"FAIL: Eager op coverage {rep['eager_pct']:.2f}% < {args.min_eager_pct:.2f}%", file=sys.stderr)
        ok = False
    if rep["l0_pct"] < args.min_l0_pct:
        print(f"FAIL: L0 op coverage {rep['l0_pct']:.2f}% < {args.min_l0_pct:.2f}%", file=sys.stderr)
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
