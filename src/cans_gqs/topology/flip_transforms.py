"""
Visualization utilities for circle topology transformations.

This module provides tools to visualize and analyze flip transformations
of circle topologies, as described in Section 2.2 of the paper.
"""

from functools import lru_cache
from typing import List, Set, Tuple, Dict

from .circle_topology import CircleTopology


# The most circles for which every expression is listed and followed through its flips.
MAX_LISTED = 9


class CircleExpression:
    """
    Represents a circle topology using nested parentheses notation.
    
    The notation uses '(' and ')' to represent circles, where matching
    pairs represent a single circle boundary.
    """
    
    def __init__(self, expr: str):
        """Initialize with a parentheses expression."""
        self.expr = expr.strip()
        self._validate()
    
    def _validate(self):
        """Validate that the expression is well-formed."""
        depth = 0
        for c in self.expr:
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
                if depth < 0:
                    raise ValueError(f"Invalid expression: {self.expr}")
        if depth != 0:
            raise ValueError(f"Unmatched parentheses: {self.expr}")
    
    def count_circles(self) -> int:
        """Count the number of circle pairs in the expression."""
        return self.expr.count('(')
    
    def factor_count(self) -> int:
        """
        Count the number of factors (top-level groups).
        
        A factor is a maximal well-formed subexpression at depth 0.
        """
        factors = 0
        depth = 0
        for c in self.expr:
            if c == '(':
                if depth == 0:
                    factors += 1
                depth += 1
            elif c == ')':
                depth -= 1
        return factors
    
    def flip_transform(self) -> Set[str]:
        """
        Generate all expressions reachable by one flip transformation.
        
        A flip turns one of the outermost circles inside out: what it held
        comes out, and everything beside it goes in. In the paper's notation
        `(A) B` becomes `A (B)`. The number of circles stays the same.
        
        Returns:
            Set of this expression and those one flip away, each with its
            factors in the order that `canonical` gives them
        """
        results = {canonical(self.expr)}
        factors = self._parse_factors()
        
        for i, factor in enumerate(factors):
            beside = ''.join(factors[:i] + factors[i+1:])
            results.add(canonical(f"{factor[1:-1]}({beside})"))
        
        return results
    
    def _parse_factors(self) -> List[str]:
        """
        Parse the expression into top-level factors.
        
        Returns:
            List of factor expressions
        """
        factors = []
        depth = 0
        current = []
        
        for c in self.expr:
            if c == '(':
                if depth == 0 and current:
                    # New factor starting
                    factors.append(''.join(current))
                    current = []
                current.append(c)
                depth += 1
            elif c == ')':
                depth -= 1
                current.append(c)
                if depth == 0:
                    # Factor complete
                    factors.append(''.join(current))
                    current = []
        
        return factors
    
    def __str__(self):
        return self.expr
    
    def __repr__(self):
        return f"CircleExpression('{self.expr}')"
    
    def __eq__(self, other):
        if isinstance(other, CircleExpression):
            return self.expr == other.expr
        return False
    
    def __hash__(self):
        return hash(self.expr)


def canonical(expr: str) -> str:
    """
    Write an expression with its factors, and theirs, in a fixed order.
    
    Circles side by side have no order, so `()(())` and `(())()` are the same.
    The factors with the most circles come first.
    """
    factors = [f"({canonical(f[1:-1])})" for f in CircleExpression(expr)._parse_factors()]
    return ''.join(sorted(factors, key=lambda f: (-len(f), f)))


def find_flip_clusters(expressions: List[str]) -> List[Set[str]]:
    """
    Find clusters of expressions connected by flip transformations.
    
    Args:
        expressions: List of circle expressions as strings
        
    Returns:
        List of sets, where each set contains expressions in the same cluster
    """
    # Several of the given expressions may be the same arrangement
    given: Dict[str, Set[str]] = {}
    for expr in expressions:
        given.setdefault(canonical(expr), set()).add(expr)
    
    visited = set()
    clusters = []
    
    for start in given:
        if start in visited:
            continue
        
        # Follow the flips to every expression that they lead to
        visited.add(start)
        queue = [start]
        cluster = set()
        
        while queue:
            current = queue.pop()
            cluster |= given[current]
            for flipped in CircleExpression(current).flip_transform():
                if flipped in given and flipped not in visited:
                    visited.add(flipped)
                    queue.append(flipped)
        
        clusters.append(cluster)
    
    return clusters


@lru_cache(maxsize=None)
def generate_expressions(n: int) -> Tuple[str, ...]:
    """
    Generate every expression for n circles, once each (OEIS A000081).
    
    Args:
        n: Number of circles
        
    Returns:
        Tuple of expressions with their factors in canonical order
    """
    if n == 0:
        return ('',)
    
    found = set()
    for smaller in generate_expressions(n - 1):
        found |= _with_one_more(smaller)
    return tuple(sorted(found))


def _with_one_more(expr: str) -> Set[str]:
    """Every expression with one more circle, which holds nothing."""
    found = {canonical(expr + '()')}
    factors = CircleExpression(expr)._parse_factors()
    for i, factor in enumerate(factors):
        rest = ''.join(factors[:i] + factors[i+1:])
        found |= {canonical(f"{rest}({inside})") for inside in _with_one_more(factor[1:-1])}
    return found


def generate_c4_expressions() -> List[str]:
    """
    Generate all 9 expressions for C_4 (4 circles).
    
    Returns the expressions shown in the paper's Figure 1.
    """
    return [
        '()()()()',  # 4 factors
        '(())()()',  # 3 factors
        '((()))()',  # 2 factors
        '(()())()',  # 2 factors
        '((()()))',  # 1 factor
        '(())(())',  # 2 factors
        '((())())',  # 1 factor
        '(()()())',  # 1 factor
        '(((())))',  # 1 factor
    ]


def analyze_flip_structure(n: int) -> Dict[str, any]:
    """
    Analyze the flip transformation structure for n circles.
    
    Args:
        n: Number of circles
        
    Returns:
        Dictionary with analysis results
    """
    if n > MAX_LISTED:
        return {
            'n': n,
            'total_topologies': CircleTopology.non_intersecting_circles(n),
            'num_clusters': CircleTopology.sphere_surface_clusters(n),
            'note': f'Counted, not listed: there are too many above {MAX_LISTED} circles'
        }
    
    exprs = generate_expressions(n)
    clusters = find_flip_clusters(exprs)
    return {
        'n': n,
        'total_topologies': len(exprs),
        'clusters': clusters,
        'num_clusters': len(clusters),
        'cluster_sizes': [len(c) for c in clusters]
    }


def print_flip_analysis(n: int = 4):
    """
    Print analysis of flip transformation clusters.
    
    Args:
        n: Number of circles (default 4)
    """
    analysis = analyze_flip_structure(n)
    
    print(f"Flip Transformation Analysis for {n} circles")
    print("=" * 60)
    print(f"Total topologies: {analysis['total_topologies']}")
    
    print(f"Number of flip-equivalence clusters: {analysis['num_clusters']}")
    
    if 'clusters' in analysis:
        print(f"Cluster sizes: {analysis['cluster_sizes']}")
        print()
        print("Clusters:")
        for i, cluster in enumerate(analysis['clusters'], 1):
            print(f"  Cluster {i} (size {len(cluster)}):")
            for expr in sorted(cluster):
                ce = CircleExpression(expr)
                print(f"    {expr} [{ce.factor_count()} factors]")
        print()
        print("Note: Each cluster represents circle topologies that are")
        print("equivalent when embedded on a sphere surface.")
    else:
        print(f"Note: {analysis['note']}")


if __name__ == "__main__":
    # Demo the flip transformation analysis
    print_flip_analysis(4)
