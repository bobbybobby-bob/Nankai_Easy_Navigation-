
"""室内寻路：单层 A*；多层用楼梯换乘图 + Dijkstra。"""

import argparse
import heapq
import json
from pathlib import Path

import numpy as np

COLORS = ["#000000", "#ffffff", "#8a8b89", "#6dcbef",
          "#ec6f37", "#cc4031", "#ccda51", "#5b5b5b"]
CORRIDOR, STAIR, EXIT = 2, 3, 5
STAIR_COST = 3.0        # 换一层楼梯的代价


#楼层名转序号
def floor_order(name):
    return int(name.split("_")[1])


#楼层名转楼栋
def group_of(name):
    return name.split("_")[0]


#读一层
def load_floor(npz_path):
    z = np.load(npz_path)
    grid = z["grid"]
    jp = npz_path.with_name(npz_path.stem + "_rooms.json")
    rooms = []
    if jp.exists():
        rooms = json.loads(jp.read_text(encoding="utf-8")).get("rooms", [])
    passable = np.isin(grid, [CORRIDOR, STAIR, EXIT]) #生成一个和 grid 同形状的布尔矩阵
    for room in rooms:
        if room.get("door"):
            r, c = room["door"]
            passable[r, c] = True #把门格标出来
    return {"name": npz_path.stem, "grid": grid, "R": grid.shape[0],
            "C": grid.shape[1], "rooms": rooms, "passable": passable}


#按名字找房间
def find_room(floor, name):
    low = name.lower() #忽略大小写
    for r in floor["rooms"]: #逐个房间比较
        if r["name"].lower() == low:
            return r
    return None


#没有门格时，找最近的可走格
def snap_to_corridor(floor, room):
    H, W = floor["grid"].shape
    best = None
    for r in range(room["r0"], room["r1"] + 1):
        for c in range(room["c0"], room["c1"] + 1):
            for dr in range(-2, 3): #不可走房间每格临近的两格
                for dc in range(-2, 3):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and floor["passable"][rr, cc]:
                        d = dr * dr + dc * dc
                        if best is None or d < best[0]:
                            best = (d, rr, cc) #返回 (距离平方, r, c)
    return best


#读楼梯表
def load_stairs(path, floors):
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    clean = {}
    for g, stairs in raw.items(): #楼栋名，所有楼梯的字典
        clean[g] = {}
        for sid, info in stairs.items(): #楼梯编号， 楼梯的数据
            entries, cells = {}, {}
            for f, cell in info.get("entries", {}).items(): #楼层，入口坐标
                if f in floors:
                    entries[f] = (int(cell[0]), int(cell[1])) # 转成元组
            for f, cs in info.get("cells", {}).items(): #楼层，格子列表
                if f in floors:
                    cells[f] = [(int(c[0]), int(c[1])) for c in cs] # 转成 (int(c[0]), int(c[1])) 元组列表
            for f, cs in cells.items():
                if f not in entries and cs:
                    entries[f] = cs[0]
            if entries or cells:
                clean[g][sid] = {"entries": entries, "cells": cells}
    return clean


#把手动楼梯格并入可走掩码
def apply_stairs(floors, stairs):
    for ss in stairs.values():
        for info in ss.values():
            for f, cells in info.get("cells", {}).items():
                if f not in floors:
                    continue
                floor = floors[f]
                H, W = floor["grid"].shape
                for r, c in cells:
                    if 0 <= r < H and 0 <= c < W: #防越界
                        floor["passable"][r, c] = True
                        floor["grid"][r, c] = STAIR
            
            for f, cell in info.get("entries", {}).items():
                if f not in floors:
                    continue
                floor = floors[f]
                H, W = floor["grid"].shape
                r, c = cell
                if 0 <= r < H and 0 <= c < W:
                    floor["passable"][r, c] = True
                    floor["grid"][r, c] = STAIR

#展开成节点表
def stair_states(stairs):
    out = {}
    for g, ss in stairs.items():
        for sid, info in ss.items():
            for f, cell in info["entries"].items():
                out[(f, sid)] = cell #{(楼层, 楼梯编号): 入口格}
    return out


#单层 A* 与多层换乘
#单层 A*
def astar_single(floor, start, goal):
    P = floor["passable"] #可走掩码
    H, W = P.shape
    def h(a, b): #曼哈顿距离
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
    openq = [(h(start, goal), 0.0, start)] #(f, g, node)，其中 f = g + h
    g = {start: 0.0} #起点代价
    parent = {} #父节点
    closed = set() #关闭表
    while openq:
        _, cost, cur = heapq.heappop(openq) #每次弹出 f 最小的节点
        if cur in closed:
            continue
        closed.add(cur)
        if cur == goal: #找到终点
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1], len(closed) #返回 (路径, 展开节点数)
        r, c = cur
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)): #遍历四邻接，越界和不可走跳过
            nb = (r + dr, c + dc)
            if 0 <= nb[0] < H and 0 <= nb[1] < W and P[nb]:
                ng = cost + 1
                if ng < g.get(nb, 1e18): #更小才更新
                    g[nb] = ng
                    parent[nb] = cur
                    heapq.heappush(openq, (ng + h(nb, goal), ng, nb))
    return [], len(closed) #表示不可达


#多层：换乘图 + Dijkstra
def plan_multi(floors, stairs, start, goal):
    entries = stair_states(stairs) #换乘图的所有楼梯口
    if start[0] not in floors or goal[0] not in floors:
        return [], [], None

    walk_cache = {} #缓存单层 A*，避免重复算

    def walk(fname, a, b):
        key = (fname, tuple(a), tuple(b))
        if key not in walk_cache:
            walk_cache[key] = astar_single(floors[fname], a, b)[0]
        return walk_cache[key]#返回路径列表

    dist = {} #{(楼层, 楼梯编号), 从起点到它的最小代价}
    prev = {} #{节点: (前驱节点, 边对象)}，用于回溯；
    pq = [] #最小堆

    #起点边：起点到起点层的每个楼梯口
    for (f, sid), cell in entries.items():
        if f != start[0]:
            continue
        path = walk(f, (start[1], start[2]), cell)
        if not path:
            continue
        st = (f, sid)
        cost = float(len(path) - 1)
        if cost < dist.get(st, 1e18):
            dist[st] = cost
            prev[st] = ("START", {"kind": "start", "floor": f, "sid": sid, "path": path})
            heapq.heappush(pq, (cost, st))

    best = None
    best_state = None
    best_goal = None

    while pq:
        d, st = heapq.heappop(pq)
        if d != dist.get(st):
            continue
        if best is not None and d >= best:
            break
        f, sid = st

        #终点边：目标层楼梯口到终点
        if f == goal[0]:
            path = walk(f, entries[st], (goal[1], goal[2]))
            if path:
                total = d + (len(path) - 1)
                if best is None or total < best:
                    best = total
                    best_state = st
                    best_goal = {"kind": "goal", "floor": f, "sid": sid, "path": path}

        #同层换乘
        for (f2, sid2), cell2 in entries.items():
            if f2 != f or sid2 == sid:
                continue
            path = walk(f, entries[st], cell2)
            if not path:
                continue
            ns = (f, sid2)
            nd = d + (len(path) - 1)
            if nd < dist.get(ns, 1e18):
                dist[ns] = nd
                prev[ns] = (st, {"kind": "transfer", "floor": f,
                                 "sid": sid, "to_sid": sid2, "path": path})
                heapq.heappush(pq, (nd, ns))

        #同楼梯换层
        for (f2, sid2), cell2 in entries.items():
            if sid2 != sid or f2 == f or group_of(f2) != group_of(f):
                continue
            nd = d + STAIR_COST * abs(floor_order(f2) - floor_order(f))
            ns = (f2, sid)
            if nd < dist.get(ns, 1e18):
                dist[ns] = nd
                prev[ns] = (st, {"kind": "vertical", "sid": sid,
                                 "from": f, "to": f2,
                                 "from_cell": entries[st], "to_cell": cell2})
                heapq.heappush(pq, (nd, ns))

    if best_state is None: #没有任何可走方案
        return [], [], None

    #从终点倒推边
    edges = []
    cur = best_state
    while cur != "START":
        p, edge = prev[cur]
        edges.append(edge)
        cur = p
    edges.reverse()
    edges.append(best_goal)

    #拼成 (楼层,r,c) 路径，画图用
    nodes = []
    for e in edges:
        if e["kind"] == "vertical":
            a = (e["from"], e["from_cell"][0], e["from_cell"][1])
            b = (e["to"], e["to_cell"][0], e["to_cell"][1])
            if not nodes or nodes[-1] != a:
                nodes.append(a)
            nodes.append(b)
        else:
            for r, c in e["path"]:
                n = (e["floor"], int(r), int(c))
                if not nodes or nodes[-1] != n:
                    nodes.append(n)
    return nodes, edges, best


#边转中文指令
def describe_edges(edges, start_name, goal_name):
    lines = [] #按边类型套中文
    for e in edges:
        n = max(0, len(e.get("path", [])) - 1)
        if e["kind"] == "start":
            lines.append(f"从 {start_name} 门口走到 {e['sid']} 楼梯口（{n} 格）")
        elif e["kind"] == "vertical":
            lines.append(f"在 {e['sid']} 从 {e['from']} 到 {e['to']}")
        elif e["kind"] == "transfer":
            lines.append(f"在 {e['floor']} 出楼梯，沿走廊走到 {e['to_sid']}（{n} 格）")
        elif e["kind"] == "goal":
            lines.append(f"从 {e['sid']} 楼梯口走到 {goal_name} 门口（{n} 格）")
    return lines


#画图
#画单层路径
def draw_single(floor, path, start_name, goal_name, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    grid = floor["grid"] #网格
    R, C = grid.shape
    fig, ax = plt.subplots(figsize=(max(8, C * 0.45), max(4, R * 0.45)), dpi=110)
    ax.imshow(grid, cmap=ListedColormap(COLORS), #底色
              norm=BoundaryNorm(np.arange(-.5, 8.5), 8),
              extent=(0, C, R, 0), interpolation="nearest")
    for c in range(C + 1): #竖网格线
        ax.axvline(c, color="black", lw=0.4, alpha=0.4)
    for r in range(R + 1): #横网格线
        ax.axhline(r, color="black", lw=0.4, alpha=0.4)
    if path: #路径
        ax.plot([c + .5 for _, c in path], [r + .5 for r, _ in path],
                color="#e6194b", lw=2.2)
        ax.scatter([path[0][1] + .5], [path[0][0] + .5], c="#2ecc71", s=70, zorder=5)
        ax.scatter([path[-1][1] + .5], [path[-1][0] + .5], c="#3498db", s=70, zorder=5)
    ax.set_xlim(0, C); ax.set_ylim(R, 0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{floor['name']}  {start_name} -> {goal_name}")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight") 
    plt.close(fig)
    print("saved:", out)


#画多层路径
def draw_multi(floors, path, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    names = [] #只画路径经过的楼层
    for f, _, _ in path:
        if f not in names:
            names.append(f)
    names = sorted(names, key=floor_order)
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 5), dpi=100)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names): #每层一个面板
        grid = floors[name]["grid"]
        R, C = grid.shape
        ax.imshow(grid, cmap=ListedColormap(COLORS),
                  norm=BoundaryNorm(np.arange(-.5, 8.5), 8),
                  extent=(0, C, R, 0), interpolation="nearest")
        seg = [(r, c) for f, r, c in path if f == name] #当前层的路径段
        if len(seg) > 1:
            ax.plot([c + .5 for r, c in seg], [r + .5 for r, c in seg],
                    color="#e6194b", lw=2)
        for i in range(len(path) - 1): #换层处画圈
            if path[i][0] != path[i + 1][0]:
                for f, r, c in (path[i], path[i + 1]):
                    if f == name:
                        ax.plot(c + .5, r + .5, "o", ms=10, mfc="none",
                                mec="#e6194b", mew=2)
        ax.set_xlim(0, C); ax.set_ylim(R, 0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name)
    fig.suptitle("多层路径（红线；圆圈 = 换层）")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


#命令行入口
def main():
    ap = argparse.ArgumentParser() #解析命令行参数
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parent.parent / "std_all"))
    ap.add_argument("--start", required=True, help="楼层:房间名，如 A_1:A101")
    ap.add_argument("--goal", required=True, help="楼层:房间名，如 A_4:A406")
    ap.add_argument("--out", default=None)
    ap.add_argument("--stairs", default=None, help="楼梯表 json，默认 <dir>/stairs.json")
    ap.add_argument("--snap-missing", action="store_true",
                    help="房间没门格时，用最近的可走格代替")
    args = ap.parse_args()

    root = Path(args.dir)
    npzs = {p.stem: p for p in root.glob("*.npz")} #楼层名转文件
    if not npzs:
        raise SystemExit(f"{root} 里没有 npz")
    floors = {name: load_floor(p) for name, p in npzs.items()}

    def resolve(spec):
        if ":" not in spec:
            raise SystemExit(f"格式应为 楼层:房间名，收到 {spec}")
        fname, room_name = spec.split(":", 1)
        if fname not in floors:
            raise SystemExit(f"没有 {fname}")
        room = find_room(floors[fname], room_name)
        if room is None:
            raise SystemExit(f"{fname} 没有房间 {room_name}")
        if room.get("door"):
            r, c = room["door"]
            return (fname, int(r), int(c)), room
        if args.snap_missing:
            hit = snap_to_corridor(floors[fname], room)
            if hit:
                print(f"警告：{room_name} 没有门格，改用最近可走格 {(hit[1], hit[2])}")
                return (fname, hit[1], hit[2]), room
        raise SystemExit(f"{room_name} 没有门格；重标该房间，或加 --snap-missing")

    start, sroom = resolve(args.start)
    goal, groom = resolve(args.goal)
    print(f"起点 {sroom['name']} 门格 {start[1:]}，终点 {groom['name']} 门格 {goal[1:]}")

    if start[0] == goal[0]: #同层
        path, expanded = astar_single(floors[start[0]], start[1:], goal[1:])
        print(f"单层：{start[0]}  路径 {len(path)} 步，展开 {expanded} 节点")
        out = args.out or str(root / f"path_{sroom['name']}_{groom['name']}.png")
        if path:
            draw_single(floors[start[0]], path, sroom["name"], groom["name"], out)
        else:
            print("不可达：检查走廊是否连通、门格是否贴到走廊")
        return

    if group_of(start[0]) != group_of(goal[0]):
        raise SystemExit("起点和终点不在同一组楼层")

    stairs_file = Path(args.stairs) if args.stairs else root / "stairs.json" 
    stairs = load_stairs(stairs_file, floors)
    apply_stairs(floors, stairs)
    nodes, edges, total = plan_multi(floors, stairs, start, goal) #换乘图求路
    if not edges:
        print("不可达：检查楼梯表里有没有连通的楼梯组合")
        return

    print(f"多层：{start[0]} -> {goal[0]}  总代价 {total:.0f}")
    for line in describe_edges(edges, sroom["name"], groom["name"]):
        print("  " + line)

    out = args.out or str(root / f"path_{sroom['name']}_{groom['name']}.png")
    draw_multi(floors, nodes, out)


if __name__ == "__main__":
    main()
