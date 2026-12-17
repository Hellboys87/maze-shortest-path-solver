import os

# '#' and '\n' -> wall bit 0; '.', 'S', 'E' -> open bit 1
_BIT = bytes.maketrans(b'#\n.SE', b'00111')
# list grid: 0 open unvisited, 1 wall (2/3 = visited from S / from E);
# open == 0 lets the hot neighbour test be `if not v` instead of `v == 3`
_CELL = bytes(1 if i in (35, 10) else 0 for i in range(256))


def _bit_bfs(m, stride, s, e, mask, cap):
    """Bidirectional BFS over Python ints used as bit sets.

    Cell i of the maze bytes (newlines included, acting as walls) is bit
    n-1-i, matching int(bitstring, 2). Expanding a frontier one level is
    four shifts and an AND. Sides alternate one full level at a time, so
    the first contact between a new frontier and the other side's visited
    set gives the exact shortest distance. Returns None if the expansion
    cap is exceeded (caller falls back to the list search).
    """
    n = len(m)
    fa = 1 << (n - 1 - s)
    fb = 1 << (n - 1 - e)
    oa = mask ^ fa          # cells not yet visited from S
    ob = mask ^ fb          # cells not yet visited from E
    va = fa
    vb = fb
    da = db = 0
    st = stride
    while fa and fb:
        da += 1
        fa = ((fa << 1) | (fa >> 1) | (fa << st) | (fa >> st)) & oa
        if fa & vb:
            return da + db
        oa ^= fa
        va |= fa
        if not fa:
            break
        db += 1
        fb = ((fb << 1) | (fb >> 1) | (fb << st) | (fb >> st)) & ob
        if fb & va:
            return da + db
        ob ^= fb
        vb |= fb
        if da + db >= cap:
            return None
        # A frontier that stays tiny while levels accumulate means a
        # winding corridor: the list search is far cheaper there.
        if da + db in (128, 512) and \
                fa.bit_count() + fb.bit_count() < (da + db) // 8:
            return None
    return -1


def _list_bfs(m, stride, s, e):
    """Bidirectional BFS over a byte grid, expanding the smaller frontier.

    The grid is padded with a wall row top and bottom; newline cells are
    walls, so neighbour indices need no bounds checks.
    """
    g = bytearray(b'\x01' * stride + m.translate(_CELL) + b'\x01' * stride)
    s += stride
    e += stride
    g[s] = 2
    g[e] = 3
    fa = [s]
    fb = [e]
    da = db = 0
    st = stride
    while fa and fb:
        if len(fa) <= len(fb):
            da += 1
            nf = []
            ap = nf.append
            for p in fa:
                q = p - 1
                v = g[q]
                if not v:
                    g[q] = 2
                    ap(q)
                elif v == 3:
                    return da + db
                q = p + 1
                v = g[q]
                if not v:
                    g[q] = 2
                    ap(q)
                elif v == 3:
                    return da + db
                q = p - st
                v = g[q]
                if not v:
                    g[q] = 2
                    ap(q)
                elif v == 3:
                    return da + db
                q = p + st
                v = g[q]
                if not v:
                    g[q] = 2
                    ap(q)
                elif v == 3:
                    return da + db
            fa = nf
        else:
            db += 1
            nf = []
            ap = nf.append
            for p in fb:
                q = p - 1
                v = g[q]
                if not v:
                    g[q] = 3
                    ap(q)
                elif v == 2:
                    return da + db
                q = p + 1
                v = g[q]
                if not v:
                    g[q] = 3
                    ap(q)
                elif v == 2:
                    return da + db
                q = p - st
                v = g[q]
                if not v:
                    g[q] = 3
                    ap(q)
                elif v == 2:
                    return da + db
                q = p + st
                v = g[q]
                if not v:
                    g[q] = 3
                    ap(q)
                elif v == 2:
                    return da + db
            fb = nf
    return -1


def _solve_maze(m):
    if m.endswith(b'\n'):
        m = m[:-1]
    nl = m.find(b'\n')
    stride = nl + 1 if nl >= 0 else len(m)
    s = m.find(b'S')
    e = m.find(b'E')
    n = len(m)
    if n < 3000:
        ans = _bit_bfs(m, stride, s, e, int(m.translate(_BIT), 2), n + 2)
        return _list_bfs(m, stride, s, e) if ans is None else ans
    sr, sc = divmod(s, stride)
    er, ec = divmod(e, stride)
    manh = abs(sr - er) + abs(sc - ec)
    oc = m.count(46) + 2
    # Bitset cost grows with distance * grid size; list cost with the
    # number of open cells visited. Corridor-like mazes (few branching
    # cells) have distances far beyond Manhattan, so send them, very
    # close S/E pairs, and very elongated mazes to the list search.
    if manh <= 64 or oc * 100 < 54 * n or manh * n > 1500 * oc:
        return _list_bfs(m, stride, s, e)
    mask = int(m.translate(_BIT), 2)
    hl = (mask >> 1) & mask
    hr = (mask << 1) & mask
    hu = (mask >> stride) & mask
    hd = (mask << stride) & mask
    branch = ((hl & hr & (hu | hd)) | (hu & hd & (hl | hr))).bit_count()
    if branch * 5 < oc:
        return _list_bfs(m, stride, s, e)
    ans = _bit_bfs(m, stride, s, e, mask, 1600 * oc // n)
    if ans is None:
        return _list_bfs(m, stride, s, e)
    return ans


def solve(data):
    mazes = data.rstrip(b'\n').split(b'\n\n')
    return b'\n'.join(str(_solve_maze(m)).encode() for m in mazes) + b'\n'


def main():
    name = [f for f in os.listdir('/input') if f.endswith('.in')][0]
    with open('/input/' + name, 'rb') as fh:
        data = fh.read()
    with open('/output/' + name[:-3] + '.out', 'wb') as fh:
        fh.write(solve(data))


if __name__ == '__main__':
    main()
