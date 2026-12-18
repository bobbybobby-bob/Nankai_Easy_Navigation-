# -*- coding: utf-8 -*-
"""Streamlit 室内寻路演示。"""

import os
from pathlib import Path

import streamlit as st

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parent / ".mplcache"))

import astar_indoor
import map_draw
import route

st.set_page_config(page_title="室内寻路演示", page_icon="🧭", layout="wide")

ROOT = Path(__file__).resolve().parent.parent / "std_all"


#读楼层和楼梯表
@st.cache_resource
def get_data(root):
    floors = route.discover(root) #读所有楼层
    stairs = astar_indoor.load_stairs(Path(root) / "stairs.json", floors) #读楼梯表
    astar_indoor.apply_stairs(floors, stairs) #把手动楼梯格并入可走掩码
    return floors, stairs


#楼层排序
def floor_key(name):
    try:
        group, num = name.split("_") #A_1转为 A, 1
        return (group, int(num))
    except Exception:
        return (name, 0)


#读数据
try:
    floors, stairs = get_data(str(ROOT))
except SystemExit as e:
    st.error(str(e))
    st.stop()

if not floors: #没有 npz
    st.error(f"没有在 {ROOT} 找到 npz，请确认上一级目录有 std_all。")
    st.stop()

#标题
st.title("室内寻路演示")
st.caption("选起点楼层/房间和终点楼层/房间 → 规划 → 按“下一步”逐段指路（同层、跨层都行）")

floor_names = sorted(floors, key=floor_key) #楼层排序

#侧边栏
with st.sidebar:
    st.header("选择路线")

    #起点：先选楼层，再选该层房间
    start_floor = st.selectbox("起点楼层", floor_names, key="start_floor")
    start_rooms = route.usable_rooms(floors[start_floor])
    start_names = [r["name"] for r in start_rooms]
    if not start_names: #起点层没有可用房间
        st.warning("起点楼层没有可用房间（没有门格的房间会被排除）")
        st.stop()
    start_name = st.selectbox("起点房间", start_names, key=f"start_room_{start_floor}") #起点房间

    #终点楼层独立选，可以和起点不同层
    goal_floor = st.selectbox("终点楼层", floor_names, key="goal_floor")
    goal_rooms = route.usable_rooms(floors[goal_floor])
    goal_names = [r["name"] for r in goal_rooms]
    if not goal_names: #终点层没有可用房间
        st.warning("终点楼层没有可用房间（没有门格的房间会被排除）")
        st.stop()
    #同一层时，默认终点不要和起点相同
    default_goal = 1 if (start_floor == goal_floor and goal_names[0] == start_name
                         and len(goal_names) > 1) else 0
    goal_name = st.selectbox("终点房间", goal_names, index=default_goal, #终点房间
                             key=f"goal_room_{goal_floor}")

    plan_btn = st.button("规划路径", type="primary", width="stretch") #只有点击那一次为 True
    reset_btn = st.button("重置", width="stretch")

    missing = [r["name"] for r in floors[start_floor]["rooms"] if not r.get("door")] #没有门格
    if missing:
        st.caption("起点层无门格、已排除：" + "、".join(missing))

#状态
for k, v in {"key": None, "nodes": [], "steps": [], "idx": 0,
             "multi": False, "error": None}.items(): #默认状态
    st.session_state.setdefault(k, v)

#选择变了就清空旧路径
sel = (start_floor, start_name, goal_floor, goal_name)
if st.session_state["key"] != sel and not plan_btn: #选择变了，旧路径失效
    st.session_state.update(nodes=[], steps=[], idx=0, multi=False, error=None)

if reset_btn: #重置
    st.session_state.update(key=None, nodes=[], steps=[], idx=0,
                            multi=False, error=None)
    st.rerun()

#同层/跨层都由 plan_trip 分派
if plan_btn:
    try:
        nodes, steps, multi, err = route.plan_trip( #统一入口
            floors, stairs, start_floor, start_name, goal_floor, goal_name)
    except Exception as e:
        nodes, steps, multi, err = [], [], False, f"规划出错：{e}"
    if err: #失败就清空旧路径
        st.session_state.update(nodes=[], steps=[], idx=0, multi=False,
                                error=err, key=sel)
    else: #成功，保存节点、指令、步数和是否跨层
        st.session_state.update(nodes=nodes, steps=steps, idx=0,
                                multi=multi, error=None, key=sel)

nodes = st.session_state["nodes"] #读回状态
steps = st.session_state["steps"]
idx = st.session_state["idx"]
multi = st.session_state["multi"]
error = st.session_state["error"]

#主体，左图右指令
left, right = st.columns([2.3, 1])

with right:
    if error:
        st.error(error)
    elif not steps:
        st.info("在左侧选好起点和终点，点“规划路径”。")
    else:
        step = steps[idx] #当前一条指令
        icon = {"start": "🚶", "straight": "⬆️", "left": "⬅️",
                "right": "➡️", "uturn": "🔄", "arrive": "🏁",
                "vertical": "🪜", "transfer": "🚶"}.get(step.kind, "•")
        st.markdown(f"### {icon} {step.text}")
        st.progress((idx + 1) / len(steps)) #进度
        st.caption(f"第 {idx + 1} / {len(steps)} 步"
                   + (f" · 本段 {step.cells} 格" if step.cells else ""))

        c1, c2 = st.columns(2) #上一步/下一步
        if c1.button("上一步", disabled=idx <= 0, width="stretch"):
            st.session_state["idx"] = idx - 1
            st.rerun()
        if c2.button("下一步", disabled=idx >= len(steps) - 1,
                     type="primary", width="stretch"):
            st.session_state["idx"] = idx + 1
            st.rerun()

        if step.kind == "arrive": #到达
            st.success(f"已到达 {goal_name}")

        with st.expander("查看完整指令"):
            for i, s in enumerate(steps):
                mark = "**→**" if i == idx else ""
                st.write(f"{mark} {i + 1}. {s.text}")

with left:
    if multi: #跨层用多层图
        fig = map_draw.render_multi(floors, nodes, steps,
                                    idx if steps else None, start_name, goal_name)
    else: #同层用单层图
        path2 = [(r, c) for f, r, c in nodes]
        fig = map_draw.render(floors[start_floor], path2, steps,
                              idx if steps else None, start_name, goal_name)
    st.pyplot(fig, width="stretch")

if nodes:
    with st.expander("调试：原始路径"):
        st.write(f"共 {len(nodes)} 个节点，起点 {nodes[0]}，终点 {nodes[-1]}")
        st.code(str(nodes))
