"""Futoshiki Blitz solver.

Each cell's possible values are a bitmask (bit v-1 set <=> value v possible).
Propagation is queue-driven: a cell that shrinks to one value removes that
value from its row and column, and every inequality a < b trims a below b's
largest remaining value and b above a's smallest remaining value (full arc
consistency for the inequality, carried through empty cells).  Whenever the
queue drains, the rows and columns that changed are scanned for hidden
singles (a value that fits in only one cell of the unit is placed there),
which feeds the queue again.  Search branches on the open cell with the
fewest remaining values (MRV), breaking ties toward the cell with the most
inequality neighbours.
"""

import os
import sys

# Per-size geometry, built once and shared by every puzzle of that size:
# peers[i] = tuple of cells sharing a row/column with i; units = rows+cols.
_GEOM = {}


def _geom(n):
    g = _GEOM.get(n)
    if g is None:
        peers = []
        for r in range(n):
            for c in range(n):
                peers.append(tuple(
                    [r * n + cc for cc in range(n) if cc != c]
                    + [rr * n + c for rr in range(n) if rr != r]))
        units = ([tuple(r * n + c for c in range(n)) for r in range(n)]
                 + [tuple(r * n + c for r in range(n)) for c in range(n)])
        cell_units = [(i // n, n + i % n) for i in range(n * n)]
        g = (peers, units, cell_units)
        _GEOM[n] = g
    return g


def _propagate(masks, peers, units, cell_units, ineq, queue, inq):
    """Drain the work queue, interleaved with hidden-single scans of the
    units that changed; return False on contradiction."""
    dirty = bytearray(len(units))
    dirty_list = []
    for i in queue:
        for u in cell_units[i]:
            if not dirty[u]:
                dirty[u] = 1
                dirty_list.append(u)
    while True:
        while queue:
            i = queue.pop()
            inq[i] = 0
            mi = masks[i]
            if mi & (mi - 1) == 0:  # singleton: evict value from row/column
                for p in peers[i]:
                    mp = masks[p]
                    if mp & mi:
                        mp &= ~mi
                        if not mp:
                            return False
                        masks[p] = mp
                        if not inq[p]:
                            inq[p] = 1
                            queue.append(p)
                        for u in cell_units[p]:
                            if not dirty[u]:
                                dirty[u] = 1
                                dirty_list.append(u)
            for j, i_is_larger in ineq[i]:
                mj = masks[j]
                if i_is_larger:  # j < i: j stays below i's largest value
                    nj = mj & ((1 << (mi.bit_length() - 1)) - 1)
                else:  # i < j: j stays above i's smallest value
                    nj = mj & ~(((mi & -mi) << 1) - 1)
                if nj != mj:
                    if not nj:
                        return False
                    masks[j] = nj
                    if not inq[j]:
                        inq[j] = 1
                        queue.append(j)
                    for u in cell_units[j]:
                        if not dirty[u]:
                            dirty[u] = 1
                            dirty_list.append(u)
        if not dirty_list:
            return True
        # Hidden singles in the changed units: a value occurring in exactly
        # one cell's mask must go in that cell.
        pending, dirty_list = dirty_list, []
        for u in pending:
            dirty[u] = 0
            once = 0
            twice = 0
            for i in units[u]:
                mi = masks[i]
                twice |= once & mi
                once |= mi
            hidden = once & ~twice
            if not hidden:
                continue
            for i in units[u]:
                mi = masks[i]
                hit = mi & hidden
                if hit and mi != hit:
                    if hit & (hit - 1):
                        return False  # two values forced into one cell
                    masks[i] = hit
                    if not inq[i]:
                        inq[i] = 1
                        queue.append(i)
                    for uu in cell_units[i]:
                        if not dirty[uu]:
                            dirty[uu] = 1
                            dirty_list.append(uu)
        if not queue and not dirty_list:
            return True


def _search(masks, peers, units, cell_units, ineq, degree):
    """masks is already fully propagated; return solved masks or None."""
    # Pick the open cell with fewest candidates (MRV), most constrained
    # first on ties.
    best = -1
    best_key = 99
    for i, mi in enumerate(masks):
        c = mi.bit_count()
        if 1 < c < best_key or (c == best_key and degree[i] > degree[best]):
            if c == 2 and degree[i] >= degree[best]:
                best, best_key = i, 2
                # cannot beat 2 candidates; keep scanning only briefly is
                # not worthwhile, but a higher-degree 2 may prune more.
            else:
                best, best_key = i, c
    if best < 0:
        return masks
    mi = masks[best]
    while mi:
        bit = mi & -mi
        mi ^= bit
        child = masks[:]
        child[best] = bit
        inq = bytearray(len(masks))
        inq[best] = 1
        if _propagate(child, peers, units, cell_units, ineq, [best], inq):
            solved = _search(child, peers, units, cell_units, ineq, degree)
            if solved is not None:
                return solved
    return None


def solve_one(n, givens, cons):
    peers, units, cell_units = _geom(n)
    full = (1 << n) - 1
    masks = [full] * (n * n)
    ineq = [[] for _ in range(n * n)]
    degree = [0] * (n * n)
    for a, b in cons:  # a < b
        ineq[a].append((b, 0))
        ineq[b].append((a, 1))
        degree[a] += 1
        degree[b] += 1
    queue = []
    inq = bytearray(n * n)
    for i, v in enumerate(givens):
        if v:
            masks[i] = 1 << (v - 1)
            queue.append(i)
            inq[i] = 1
    # Seed the queue with every inequality endpoint too, so bounds are
    # trimmed even where no given touches the chain.
    for a, b in cons:
        if not inq[a]:
            inq[a] = 1
            queue.append(a)
        if not inq[b]:
            inq[b] = 1
            queue.append(b)
    if not _propagate(masks, peers, units, cell_units, ineq, queue, inq):
        return None
    return _search(masks, peers, units, cell_units, ineq, degree)


def solve_batch(data):
    nums = list(map(int, data.split()))
    pos = 0
    out_lines = []
    if not nums:
        return ""
    t = nums[0]
    pos = 1
    for _ in range(t):
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        m = n * n
        givens = nums[pos:pos + m]
        pos += m
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        masks = solve_one(n, givens, cons)
        vals = [str(mi.bit_length()) for mi in masks]
        for r in range(n):
            out_lines.append(" ".join(vals[r * n:(r + 1) * n]))
    return "\n".join(out_lines) + "\n"


def main():
    # Grading: the only file in /input is <id>.in; answer to /output/<id>.out.
    # By hand (the brief's sample command): stdin -> stdout.
    try:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        result = solve_batch(data)
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + name[:-3] + ".out", "w") as fh:
            fh.write(result)
    else:
        sys.stdout.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
