#!/usr/bin/env python3
"""Deterministic checks: exact finite-graph enumeration and Decimal iteration."""

from decimal import Decimal as D, localcontext
from fractions import Fraction
from itertools import product


def diamond(depth):
    edges = [(0, 1)]
    vertex_count = 2
    for _ in range(depth):
        refined = []
        for left, right in edges:
            upper, lower = vertex_count, vertex_count + 1
            refined.extend(((left, upper), (upper, right), (left, lower), (lower, right)))
            vertex_count += 2
        edges = refined
    return vertex_count, edges


def enumerate_configurations(depth):
    vertex_count, edges = diamond(depth)
    edge_count = len(edges)
    crossing = [0] * (edge_count + 1)
    reaches_either = [0] * (edge_count + 1)
    reaches_first = [0] * (edge_count + 1)

    for mask in range(1 << edge_count):
        adjacency = [[] for _ in range(vertex_count)]
        occupied = 0
        for index, (left, right) in enumerate(edges):
            if mask & (1 << index):
                occupied += 1
                adjacency[left].append(right)
                adjacency[right].append(left)

        def cluster(mark):
            reached = {mark}
            to_visit = [mark]
            while to_visit:
                vertex = to_visit.pop()
                for neighbor in adjacency[vertex]:
                    if neighbor not in reached:
                        reached.add(neighbor)
                        to_visit.append(neighbor)
            return reached

        first_cluster = cluster(0)
        both_clusters = first_cluster | cluster(1)
        crossing[occupied] += 1 in first_cluster
        reaches_either[occupied] += sum(a in both_clusters or b in both_clusters for a, b in edges)
        reaches_first[occupied] += sum(a in first_cluster or b in first_cluster for a, b in edges)

    return crossing, reaches_either, reaches_first


def evaluate_counts(counts, p):
    edge_count = len(counts[0]) - 1
    weights = [p**j * (1 - p)**(edge_count - j) for j in range(edge_count + 1)]
    crossing, either, first = [sum(c * w for c, w in zip(row, weights)) for row in counts]
    return crossing, either / edge_count, first / edge_count


def reliability(p):
    return p * p * (2 - p * p)


def transfer(q, either, first):
    return (
        q * either + (1 - q) * first,
        q**3 * either + (1 - q) * (1 + 2 * q + 3 * q * q) * first / 2,
    )


def check_exact():
    enumeration = [enumerate_configurations(depth) for depth in range(3)]
    for depth, counts in enumerate(enumeration):
        edge_count = len(counts[0]) - 1
        print(f"depth={depth} edges={edge_count} configurations={1 << edge_count}")
        for numerator in range(17):
            p = Fraction(numerator, 16)
            expected = 1, 1
            q = p
            for _ in range(depth):
                either, first = expected
                only_one = 2 * (either - first)
                both = 2 * first - either
                diagonal = (1 - q) * (1 - q * q)
                next_one = (1 + q) * (1 - q * q) * only_one / 2 + diagonal * both
                next_both = q * q * (1 + q) * only_one / 2 + (1 - diagonal) * both
                expected = transfer(q, either, first)
                assert expected == (next_one + next_both, next_one / 2 + next_both)
                q = reliability(q)
            actual = evaluate_counts(counts, p)
            assert actual == (q, *expected), (depth, p, actual, expected)
        for p in (Fraction(0), Fraction(1, 2), Fraction(1)):
            print(f"  p={p} (crossing, A, B)={tuple(map(str, evaluate_counts(counts, p)))}")
    print("Exact equality on 17 rational points for each probability polynomial of degree <=16.")
    print("Both transfer derivations agree at every enumerated parameter.")
    q, either, first = evaluate_counts(enumeration[1], Fraction(1, 2))
    assert (either, first) == (1, Fraction(13, 16))
    assert transfer(q, either, first)[0] < either
    assert evaluate_counts(enumeration[0], Fraction(0)) == (0, 1, 1)
    assert evaluate_counts(enumeration[2], Fraction(0)) == (0, Fraction(1, 2), Fraction(1, 4))


def check_window(precision):
    with localcontext() as context:
        context.prec = precision
        s = (D(5).sqrt() - 1) / 2
        zeta = 4 * s * (1 - s * s)
        diagonal = (1 - s) * (1 + 2 * s + 3 * s * s) / 2
        discriminant = ((s - diagonal)**2 + 4 * (1 - s) * s**3).sqrt()
        rho = (s + diagonal + discriminant) / 2
        sigma = (s + diagonal - discriminant) / (2 * rho)
        critical_amplitude = (1 / rho - sigma) / (1 - sigma)
        alpha = -rho.ln() / D(2).ln()
        root_five = D(5).sqrt()
        trace = 12 * s**2 + 2
        minor_sum = 24 * s**2 + 32 * s**4 - 16 * s**6 - 8 * s**7
        determinant = 64 * s**4 - 32 * s**6
        eigenvalue = 7 - 2 * root_five + (73 - 32 * root_five).sqrt()
        assert abs(trace - (20 - 6 * root_five)) < D("1e-160")
        assert abs(minor_sum - (120 - 48 * root_five)) < D("1e-160")
        assert abs(minor_sum - (36 * root_five - 68)) > D(".1")
        assert abs(determinant - (32 * root_five - 64)) < D("1e-160")
        assert abs(4 * rho - eigenvalue) < D("1e-160")
        values = {}
        depths = (8, 16, 32, 64, 128, 256)
        parameters = tuple(map(D, ("0", ".125", "1", "10", "100", "1e30")))
        tolerance = D("1e-100")

        for depth, lam in product(depths, parameters):
            q = s + lam / zeta**depth
            if q >= 1:
                continue
            either = first = D(1)
            for step in range(depth):
                assert abs(q - s) <= lam / zeta**(depth - step) + tolerance
                either, first = (term / rho for term in transfer(q, either, first))
                q = reliability(q)
            assert either > 0
            values[depth, lam] = either

        assert abs(values[256, D(0)] - critical_amplitude) < D("1e-85")
        for depth in depths:
            row = [values[depth, lam] for lam in parameters if (depth, lam) in values]
            assert all(left < right for left, right in zip(row, row[1:])), row
        for lam in parameters[:-1]:
            assert abs(values[256, lam] - values[128, lam]) < D("1e-19")
        return (s, zeta, rho, alpha, critical_amplitude), values


def main():
    print("Command: python3 -B check_scaling.py")
    print("Seed: none (deterministic, exhaustive for the finite graphs)")
    check_exact()
    constants, values = check_window(180)
    _, higher_precision = check_window(240)
    with localcontext() as context:
        context.prec = 180
        assert all(abs(value - higher_precision[key]) < D("1e-125") for key, value in values.items())
    print("Decimal precisions: 180 and 240, table entries agree within 1e-125.")
    for name, value in zip(("p_*", "zeta", "rho", "alpha", "critical amplitude"), constants):
        print(f"{name} = {value:.18f}")
    print("Critical offspring matrix characteristic polynomial and eigenvalue cross-check passed.")
    print("depth lambda rho^(-depth)*A_depth")
    for (depth, lam), value in values.items():
        print(f"{depth:5} {lam:>6} {value:.18f}")
    print("Depths: 8, 16, 32, 64, 128, 256. Invalid p_*+lambda*zeta^(-depth)>=1 omitted.")
    print("The depth-128 and depth-256 values agree within 1e-19 for 0<=lambda<=100 in the table.")


if __name__ == "__main__":
    main()
