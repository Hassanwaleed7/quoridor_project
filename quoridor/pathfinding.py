from collections import deque

SIZE = 9
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _neighbours(blocked, r, c):
    for dr, dc in _DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < SIZE and 0 <= nc < SIZE and (r, c, nr, nc) not in blocked:
            yield nr, nc


def bfs_distance(game, start, goal_row):
    blocked = game.blocked
    if start[0] == goal_row:
        return 0
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        (r, c), d = queue.popleft()
        for nxt in _neighbours(blocked, r, c):
            if nxt in seen:
                continue
            if nxt[0] == goal_row:
                return d + 1
            seen.add(nxt)
            queue.append((nxt, d + 1))
    return None


def distance_map(game, goal_row):
    blocked = game.blocked
    dist = {(goal_row, c): 0 for c in range(SIZE)}
    queue = deque(dist)
    while queue:
        cur = queue.popleft()
        for nxt in _neighbours(blocked, *cur):
            if nxt not in dist:
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)
    return dist


def bfs_path(game, start, goal_row):
    blocked = game.blocked
    if start[0] == goal_row:
        return [start]
    parent = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt in _neighbours(blocked, *cur):
            if nxt in parent:
                continue
            parent[nxt] = cur
            if nxt[0] == goal_row:
                path = [nxt]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                return path[::-1]
            queue.append(nxt)
    return None


def shortest_distance(game, player):
    goal = 0 if player == 0 else SIZE - 1
    return bfs_distance(game, game.pawns[player], goal)
