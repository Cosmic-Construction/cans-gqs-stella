"""
Topologically Distinct Sets of Non-intersecting Circles in the Plane

This module implements algorithms to count topologically distinct arrangements
of circles based on the paper "Topologically Distinct Sets of Non-intersecting
Circles in the Plane" (arXiv:1603.00077).

The main questions addressed:
1. How many different topologies of nested circles exist when pairs may intersect?
2. How many different topologies exist when triples may intersect?
"""

from typing import Dict, List, Tuple
from functools import lru_cache

# The ways circles can cross in a cluster of two or three (paper, Sections 4 and 5).
# Each entry: how many circles, how many shapes of this kind, and the cycle index
# of the regions inside, as {lengths of the cycles: how many symmetries have them}.
CROSSINGS: Tuple[Tuple[int, int, Dict[Tuple[int, ...], int]], ...] = (
    # Two circles crossing: the lens stays, the two sides can swap.
    (2, 1, {(1, 1, 1): 1, (1, 2): 1}),
    # The RGB spot, and its torn version.
    (3, 2, {(1,) * 7: 1, (1, 1, 1, 2, 2): 3, (1, 3, 3): 2}),
    # A chain of three.
    (3, 1, {(1,) * 5: 1, (1, 2, 2): 1}),
    # The chain pressed together, and the same with a shrunken middle circle.
    (3, 2, {(1,) * 7: 1, (1,) * 5 + (2,): 1, (1, 1, 1, 2, 2): 1, (1, 2, 2, 2): 1}),
    # The bundle, which has no symmetry.
    (3, 1, {(1,) * 5: 1}),
)


class CircleTopology:
    """
    Analyzes topologically distinct sets of circles in the plane.
    
    This class provides methods to compute the number of topologically
    distinct arrangements of circles with different intersection constraints.
    """
    
    @staticmethod
    @lru_cache(maxsize=None)
    def rooted_trees(n: int) -> int:
        """
        Compute the number of unlabeled rooted trees with n nodes (OEIS A000081).
        
        This counts the topologically distinct arrangements of n-1 non-intersecting
        circles in the plane. The recurrence is based on the theory of rooted trees.
        
        Args:
            n: The number of nodes in the tree
            
        Returns:
            The number of unlabeled rooted trees with n nodes
        """
        if n == 0:
            return 0
        if n == 1:
            return 1
        if n == 2:
            return 1
        
        # Use the recurrence relation for rooted trees
        # a(n) = (1/(n-1)) * sum_{i=1}^{n-1} a(i) * (sum_{d|n-i} d * a(d))
        result = 0
        for i in range(1, n):
            # Compute sum of d * a(d) for all divisors d of (n-i)
            divisor_sum = 0
            remainder = n - i
            for d in range(1, remainder + 1):
                if remainder % d == 0:
                    divisor_sum += d * CircleTopology.rooted_trees(d)
            result += CircleTopology.rooted_trees(i) * divisor_sum
        
        return result // (n - 1)
    
    @staticmethod
    @lru_cache(maxsize=None)
    def catalan_number(n: int) -> int:
        """
        Compute the n-th Catalan number.
        
        Catalan numbers count non-intersecting circles (nested structures).
        C(n) = (2n)! / ((n+1)! * n!)
        
        Args:
            n: The index of the Catalan number
            
        Returns:
            The n-th Catalan number
        """
        if n <= 1:
            return 1
        
        # Use recursive formula: C(n) = sum(C(i) * C(n-1-i)) for i=0 to n-1
        result = 0
        for i in range(n):
            result += CircleTopology.catalan_number(i) * CircleTopology.catalan_number(n - 1 - i)
        return result
    
    @staticmethod
    @lru_cache(maxsize=None)
    def unrooted_trees(n: int) -> int:
        """
        Compute the number of unlabeled unrooted (free) trees with n nodes (OEIS A000055).
        
        This counts equivalence classes of trees on a sphere surface, where flip
        transformations identify topologies that differ only by orientation.
        
        Uses Otter's formula: t(n) = a(n) - b(n)
        where a(n) is rooted trees and b(n) accounts for bicentered trees.
        
        Args:
            n: The number of nodes in the tree
            
        Returns:
            The number of unlabeled unrooted trees with n nodes
        """
        if n == 0:
            return 1  # Empty tree (convention for OEIS A000055)
        if n == 1:
            return 1
        if n == 2:
            return 1
        
        # Start with rooted trees count
        a_n = CircleTopology.rooted_trees(n)
        
        # Compute correction term for bicentered trees
        # b(n) = (1/2) * (sum_{k=0}^{n} a(k) * a(n-k) - a(n/2)) if n even
        # b(n) = (1/2) * (sum_{k=0}^{n} a(k) * a(n-k)) if n odd
        correction = 0
        for k in range(n + 1):
            correction += CircleTopology.rooted_trees(k) * CircleTopology.rooted_trees(n - k)
        
        if n % 2 == 0:
            # For even n, subtract the middle term
            middle_term = CircleTopology.rooted_trees(n // 2)
            correction -= middle_term
        
        correction = correction // 2
        
        return a_n - correction
    
    @staticmethod
    def non_intersecting_circles(n: int) -> int:
        """
        Count topologically distinct sets of n non-intersecting circles.
        
        This corresponds to counting unlabeled rooted trees with n+1 nodes (OEIS A000081),
        since n non-intersecting circles form a tree structure.
        
        Args:
            n: Number of circles
            
        Returns:
            Number of topologically distinct arrangements
        """
        # n circles correspond to rooted trees with n+1 nodes
        return CircleTopology.rooted_trees(n + 1)
    
    @staticmethod
    def sphere_surface_clusters(n: int) -> int:
        """
        Count topologically distinct sets when embedded on a sphere surface (3D).
        
        Embedding on a sphere identifies planar topologies that differ only by
        flip transformations. This corresponds to unrooted trees (OEIS A000055).
        
        Args:
            n: Number of circles
            
        Returns:
            Number of sphere surface equivalence classes
        """
        # n circles correspond to unrooted trees with n+1 nodes
        return CircleTopology.unrooted_trees(n + 1)
    
    @staticmethod
    def hypersphere_4d_clusters(n: int) -> int:
        """
        Count distinct sets of n separate spheres in a 3-sphere, the surface of a 4D ball.
        
        This is the sphere count again (OEIS A000055), and so it stays in every
        higher dimension. Separate spheres cut a 3-sphere into regions. Joining
        two regions that share a sphere gives a free tree, every free tree can be
        built, and with room to slide the spheres past each other the tree is all
        that is left to tell two sets apart. See SOLUTION.md in
        https://github.com/Cosmic-Construction/topcyc81.
        
        Args:
            n: Number of spheres
            
        Returns:
            Number of 3-sphere equivalence classes
        """
        return CircleTopology.sphere_surface_clusters(n)
    
    @staticmethod
    @lru_cache(maxsize=None)
    def _arrangements(n: int, most: int) -> int:
        """
        Count the arrangements of n circles whose crossing clusters have at most `most`.
        
        An arrangement is a collection of single pieces side by side, so the
        counts are the Euler transform of those of the single pieces.
        
        Args:
            n: Number of circles
            most: Largest number of circles that may cross in one cluster (1, 2 or 3)
            
        Returns:
            Number of topologically distinct arrangements
        """
        if n == 0:
            return 1
        
        # a(n) = (1/n) * sum_{k=1}^{n} a(n-k) * (sum_{d|k} d * single(d))
        result = 0
        for k in range(1, n + 1):
            divisor_sum = sum(d * CircleTopology._single_pieces(d, most)
                              for d in range(1, k + 1) if k % d == 0)
            result += divisor_sum * CircleTopology._arrangements(n - k, most)
        return result // n
    
    @staticmethod
    @lru_cache(maxsize=None)
    def _single_pieces(n: int, most: int) -> int:
        """
        Count the arrangements of n circles that are one piece: one factor in the paper.
        
        The outside of a piece is either one circle, holding anything, or a
        cluster of crossing circles with anything in each of its regions.
        """
        result = CircleTopology._arrangements(n - 1, most)
        for circles, shapes, cycle_index in CROSSINGS:
            if circles <= min(n, most):
                result += shapes * CircleTopology._fillings(n - circles, most, cycle_index)
        return result
    
    @staticmethod
    def _fillings(n: int, most: int, cycle_index: Dict[Tuple[int, ...], int]) -> int:
        """
        Count the ways to put n circles into the regions of a cluster, up to symmetry.
        
        By Polya's theorem, regions that a symmetry moves round in a cycle of
        length j hold the same thing, so together they count as X(z^j), where
        X(z) is the generating function of the arrangements.
        """
        total = 0
        for cycles, symmetries in cycle_index.items():
            product = [1] + [0] * n
            for j in cycles:
                product = [sum(CircleTopology._arrangements(i, most) * product[k - i * j]
                               for i in range(k // j + 1))
                           for k in range(n + 1)]
            total += symmetries * product[n]
        return total // sum(cycle_index.values())
    
    @staticmethod
    @lru_cache(maxsize=None)
    def one_pair_intersects(n: int) -> int:
        """
        Count the arrangements in which exactly one pair of circles crosses.
        
        This is |X_n| in the paper (Section 4), and the column with two crossing
        points in the triangle OEIS A261070. One piece holds the crossing pair:
        it is a circle round a smaller such arrangement, or the pair itself with
        separate circles in its three regions. Any separate circles go beside it.
        
        Args:
            n: Number of circles
            
        Returns:
            Number of topologically distinct arrangements with one crossing pair
        """
        _, _, lens = CROSSINGS[0]
        result = 0
        for k in range(2, n + 1):
            piece = (CircleTopology.one_pair_intersects(k - 1)
                     + CircleTopology._fillings(k - 2, 1, lens))
            result += piece * CircleTopology.non_intersecting_circles(n - k)
        return result
    
    @staticmethod
    def pairs_may_intersect(n: int) -> int:
        """
        Count topologically distinct sets when pairs of circles may intersect.
        
        Any number of pairs may cross, but no circle crosses more than one
        other. This is |2X_n| in the paper (Section 4.4).
        
        Args:
            n: Number of circles
            
        Returns:
            Number of topologically distinct arrangements where pairs may intersect
        """
        return CircleTopology._arrangements(n, 2)
    
    @staticmethod
    def triples_may_intersect(n: int) -> int:
        """
        Count topologically distinct sets when triples of circles may intersect.
        
        Circles may cross in clusters of two or three. This is |3X_n| in the
        paper (Section 5). From five circles on, the paper's printed table (252,
        1019, 4127, ...) is lower than its own recurrence, which gives 296, 1561,
        8479, ...; the tests list the arrangements one by one and agree with the
        recurrence. OEIS A250001 allows larger clusters as well, so it agrees
        only up to three circles.
        
        Args:
            n: Number of circles
            
        Returns:
            Number of topologically distinct arrangements where triples may intersect
        """
        return CircleTopology._arrangements(n, 3)
    
    @staticmethod
    def generate_sequence(max_n: int, intersection_type: str = 'none') -> List[int]:
        """
        Generate a sequence of counts for different numbers of circles.
        
        Args:
            max_n: Maximum number of circles to compute
            intersection_type: Type of intersection allowed ('none', 'pairs', 'triples')
            
        Returns:
            List of counts for n=0 to max_n
        """
        if intersection_type == 'none':
            return [CircleTopology.non_intersecting_circles(n) for n in range(max_n + 1)]
        elif intersection_type == 'pairs':
            return [CircleTopology.pairs_may_intersect(n) for n in range(max_n + 1)]
        elif intersection_type == 'triples':
            return [CircleTopology.triples_may_intersect(n) for n in range(max_n + 1)]
        else:
            raise ValueError(f"Unknown intersection type: {intersection_type}")
    
    @staticmethod
    def generating_function_coefficients(max_n: int, intersection_type: str = 'none') -> Dict[int, int]:
        """
        Compute coefficients of the generating function.
        
        The generating function G(x) = sum(a_n * x^n) where a_n is the
        count of topologically distinct arrangements of n circles.
        
        Args:
            max_n: Maximum degree of the polynomial
            intersection_type: Type of intersection allowed ('none', 'pairs', 'triples')
            
        Returns:
            Dictionary mapping degree to coefficient
        """
        sequence = CircleTopology.generate_sequence(max_n, intersection_type)
        return {n: sequence[n] for n in range(len(sequence))}


def main():
    """
    Main function to demonstrate the circle topology analysis.
    """
    print("Topologically Distinct Sets of Non-intersecting Circles")
    print("=" * 80)
    print()
    
    # Display the dimensional progression table
    print("Surface Topology Dimension Progression")
    print("=" * 80)
    print()
    print("Mathematical progression through dimensions:")
    print("  1D (Catalan A000108):        Ordered arrangements on a line")
    print("  2D (Rooted trees A000081):   Forget the order")
    print("  3D (Unrooted trees A000055): Forget the root (flips)")
    print("  4D (Unrooted trees A000055): Nothing more to forget")
    print()
    print("-" * 80)
    print(f"{'N':<4} {'1D Linear':<12} {'2D Planar':<12} {'3D Sphere':<15} {'4D Hypersphere':<15}")
    print(f"{'':4} {'(Catalan)':<12} {'(Rooted)':<12} {'(Unrooted)':<15} {'(Unrooted)':<15}")
    print("-" * 80)
    
    max_n = 9
    for n in range(max_n + 1):
        catalan = CircleTopology.catalan_number(n)
        planar = CircleTopology.non_intersecting_circles(n)
        sphere = CircleTopology.sphere_surface_clusters(n)
        hypersphere = CircleTopology.hypersphere_4d_clusters(n)
        print(f"{n:<4} {catalan:<12} {planar:<12} {sphere:<15} {hypersphere:<15}")
    
    print()
    print("OEIS Sequences:")
    print("  1D: A000108 (Catalan numbers)")
    print("  2D: A000081 (Rooted trees)")
    print("  3D: A000055 (Unrooted/free trees)")
    print("  4D: A000055 (the same)")
    print()
    
    # Additional analysis sections
    print("=" * 80)
    print("Intersection Constraint Analysis")
    print("=" * 80)
    print()
    
    # Compute and display results for non-intersecting circles
    print("Case: Non-intersecting circles (2D Planar)")
    print("-" * 60)
    for n in range(11):
        count = CircleTopology.non_intersecting_circles(n)
        print(f"n={n:2d}: {count:6d} distinct topologies")
    print()
    
    # Compute and display results for a single crossing pair
    print("Case: Exactly one pair of circles intersects")
    print("-" * 60)
    for n in range(11):
        count = CircleTopology.one_pair_intersects(n)
        print(f"n={n:2d}: {count:6d} distinct topologies")
    print()
    
    # Compute and display results for pairs intersecting
    print("Case (i): Pairs of circles may intersect")
    print("-" * 60)
    for n in range(11):
        count = CircleTopology.pairs_may_intersect(n)
        print(f"n={n:2d}: {count:6d} distinct topologies")
    print()
    
    # Compute and display results for triples intersecting
    print("Case (ii): Triples of circles may intersect")
    print("-" * 60)
    for n in range(11):
        count = CircleTopology.triples_may_intersect(n)
        print(f"n={n:2d}: {count:6d} distinct topologies")
    print()
    
    # Display generating function coefficients
    print("Generating Function Coefficients (first 8 terms)")
    print("-" * 60)
    gf_none = CircleTopology.generating_function_coefficients(7, 'none')
    gf_pairs = CircleTopology.generating_function_coefficients(7, 'pairs')
    gf_triples = CircleTopology.generating_function_coefficients(7, 'triples')
    
    print("Non-intersecting: ", [gf_none[i] for i in range(8)])
    print("Pairs intersect:  ", [gf_pairs[i] for i in range(8)])
    print("Triples intersect:", [gf_triples[i] for i in range(8)])


if __name__ == "__main__":
    main()
