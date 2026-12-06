"""Explicit-graph runner for the harness: nodes are functions of the episode, edges are a per-arm table.

A node returns the name of the next node, or None to end. The runner checks every returned edge
against the table, so an arm can only move along its declared graph; who picks the edge (code or model)
is the node's business. Every transition is logged as an episode event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Graph:
    name: str
    start: str
    nodes: dict[str, Callable]
    edges: dict[str, tuple[str, ...]]

    def __post_init__(self):
        missing = {self.start, *self.edges, *(n for targets in self.edges.values() for n in targets)} - set(self.nodes)
        if missing:
            raise ValueError(f"{self.name}: edges name unknown nodes {sorted(missing)}")

    def mermaid(self) -> str:
        """Diagram of the declared graph, for the paper and docs."""
        lines = ["flowchart TD", f"    start(( )) --> {self.start}"]
        lines += [f"    {source} --> {target}" for source, targets in self.edges.items() for target in targets]
        return "\n".join(lines)


def run(graph: Graph, ep, max_steps: int = 200) -> None:
    node = graph.start
    for _ in range(max_steps):
        following = graph.nodes[node](ep)
        if following is None:
            return
        if following not in graph.edges.get(node, ()):
            raise RuntimeError(f"{graph.name}: undeclared edge {node} -> {following}")
        ep.events.append({"type": "transition", "from": node, "to": following})
        node = following
    raise RuntimeError(f"{graph.name}: more than {max_steps} steps")
