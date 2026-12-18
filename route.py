# -*- coding: utf-8 -*-
"""格子路径 -> 直行段 -> 指路话术。"""

from dataclasses import dataclass
from pathlib import Path

from astar_indoor import load_floor, astar_single, find_room, plan_multi

DIRS = {(-1, 0): "N", (1, 0): "S", (0, 1): "E", (0, -1): "W"} #四方向
CN = {"N": "北", "S": "南", "E": "东", "W": "西"} #中文方向
ARROW = {"N": "↑", "S": "↓", "E": "→", "W": "←"} #箭头

#上一段 -> 下一段的转向
TURN = {
    ("N", "N"): "straight", ("N", "E"): "right", ("N", "S"): "uturn", ("N", "W"): "left",
    ("E", "N"): "left", ("E", "E"): "straight", ("E", "S"): "right", ("E", "W"): "uturn",
    ("S", "N"): "uturn", ("S", "E"): "left", ("S", "S"): "straight", ("S", "W"): "right",
    ("W", "N"): "right", ("W", "E"): "uturn", ("W", "S"): "left", ("W", "W"): "straight",
}

KIND_CN = {"start": "出发", "straight": "直行", "left": "左转",
           "right": "右转", "uturn": "掉头", "arrive": "到达"} #类型中文


#一条指令
@dataclass
class Step:
    kind: str #出发/直行/左转/右转/到达
    direction: str #N/E/S/W
    cells: int #走几格
    text: str #给用户看的文案
    start_idx: int #在路径里的起始下标
    end_idx: int #在路径里的结束下标


#读所有楼层
def discover(root):
    root = Path(root)
    floors = {}
    for p in sorted(root.glob("*.npz")): #按文件名排序
        floors[p.stem] = load_floor(p)
    return floors


#过滤没有门格的房间
def usable_rooms(floor):
    return [r for r in floor["rooms"] if r.get("door")] #只留有门格的


#路径 -> 方向序列
def _moves(path):
    out = []
    for (r0, c0), (r1, c1) in zip(path, path[1:]): #相邻两格做差
        out.append(DIRS[(r1 - r0, c1 - c0)])
    return out


#合并连续同方向
def _runs(moves):
    runs = []
    for d in moves:
        if runs and runs[-1][0] == d: #同方向就加长
            runs[-1][1] += 1
        else:
            runs.append([d, 1])
    return runs


#套文案
def _text(kind, direction, cells, start_name, goal_name):
    if kind == "start":
        return f"从「{start_name}」门口出发，向{CN[direction]}直行 {cells} 格"
    if kind == "straight":
        return f"继续向{CN[direction]}直行 {cells} 格"
    if kind == "left":
        return f"左转，向{CN[direction]}直行 {cells} 格"
    if kind == "right":
        return f"右转，向{CN[direction]}直行 {cells} 格"
    if kind == "uturn":
        return f"掉头，向{CN[direction]}直行 {cells} 格"
    return f"到达「{goal_name}」门口，进入教室"


#规划并生成指令
def plan(floors, floor_name, start_name, goal_name):
    if floor_name not in floors:
        return [], [], f"没有楼层 {floor_name}"
    floor = floors[floor_name]
    sroom = find_room(floor, start_name)
    groom = find_room(floor, goal_name)
    if sroom is None or groom is None: #房间不存在
        return [], [], "房间不存在"
    if sroom["name"] == groom["name"]: #起点=终点
        step = Step("arrive", "N", 0, f"你已经在「{start_name}」",
                    0, 0)
        return [], [step], None
    if not sroom.get("door") or not groom.get("door"): #没有门格
        return [], [], "起点或终点没有门格，请重新标注"

    path, _ = astar_single(floor, tuple(sroom["door"]), tuple(groom["door"])) #同层 A*
    if not path: #A* 没结果
        return [], [], "不可达：检查走廊连通性和门格位置"

    runs = _runs(_moves(path)) #合并连续同方向
    steps = []
    pos = 0
    prev = None
    for direction, cells in runs:
        if prev is None: #第一段
            kind = "start"
        else:
            kind = TURN[(prev, direction)] #查转向表
        steps.append(Step(kind, direction, cells, #记录这一段的起止下标
                          _text(kind, direction, cells, sroom["name"], groom["name"]),
                          pos, pos + cells))
        pos += cells
        prev = direction

    steps.append(Step("arrive", prev or "N", 0, #最后加到达
                      _text("arrive", prev or "N", 0, sroom["name"], groom["name"]),
                      len(path) - 1, len(path) - 1))
    return path, steps, None


#把换乘图的边转成“下一步”指令
def _steps_from_edges(nodes, edges, start_name, goal_name):
    steps = [] #存每段指令
    pos = 0
    for e in edges:
        if e["kind"] == "vertical": #换层
            start, end = pos, pos + 1
            text = f"在 {e['sid']} 从 {e['from']} 到 {e['to']}"
            kind, cells = "vertical", 0
        else:
            n = max(0, len(e.get("path", [])) - 1)
            start, end = pos, pos + n
            if e["kind"] == "start": #起点到楼梯
                text = f"从「{start_name}」门口走到 {e['sid']} 楼梯口（{n} 格）"
                kind = "start"
            elif e["kind"] == "transfer": #同层换乘
                text = f"在 {e['floor']} 出楼梯，沿走廊走到 {e['to_sid']}（{n} 格）"
                kind = "transfer"
            else:
                text = f"从 {e['sid']} 楼梯口走到「{goal_name}」门口（{n} 格）"
                kind = "arrive"
            cells = n
        steps.append(Step(kind, "N", cells, text, start, end)) #记下这一段的起点和终点
        pos = end
    return steps


#一次完整行程：同层走 plan，跨层走换乘图
def plan_trip(floors, stairs, start_floor, start_name, goal_floor, goal_name):
    if start_floor == goal_floor: #同层走 plan
        path, steps, err = plan(floors, start_floor, start_name, goal_name)
        if err:
            return [], [], False, err
        nodes = [(start_floor, r, c) for r, c in path]
        return nodes, steps, False, None

    #跨层：先检查楼层、房间、门格
    if start_floor not in floors or goal_floor not in floors:
        return [], [], True, "楼层不存在"
    sroom = find_room(floors[start_floor], start_name)
    groom = find_room(floors[goal_floor], goal_name)
    if sroom is None or groom is None: #房间不存在
        return [], [], True, "房间不存在"
    if not sroom.get("door") or not groom.get("door"): #没有门格
        return [], [], True, "起点或终点没有门格，请重新标注"

    nodes, edges, total = plan_multi( #换乘图求路
        floors, stairs, (start_floor, *sroom["door"]), (goal_floor, *groom["door"]))
    if not edges: #换乘图没结果
        return [], [], True, "不可达：检查 stairs.json 和走廊连通性"
    steps = _steps_from_edges(nodes, edges, sroom["name"], groom["name"]) #边转指令
    return nodes, steps, True, None
