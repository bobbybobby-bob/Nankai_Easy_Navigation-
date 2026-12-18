# -*- coding: utf-8 -*-
"""把网格和路径画成 matplotlib 图。"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

COLORS = ["#000000", "#ffffff", "#8a8b89", "#6dcbef",
          "#ec6f37", "#cc4031", "#ccda51", "#5b5b5b"]
LEGEND = ["中庭", "教室", "走廊", "楼梯", "休息室", "出入口", "未知", "深灰"]


#画一层网格、路径和当前位置
def render(floor, path, steps, idx, start_name, goal_name):
    grid = floor["grid"] #网格
    R, C = grid.shape
    fig, ax = plt.subplots(figsize=(max(8, C * 0.45), max(4.5, R * 0.45 + 0.6)), dpi=110)
    ax.imshow(grid, cmap=ListedColormap(COLORS), #底色
              norm=BoundaryNorm(np.arange(-.5, 8.5), 8),
              extent=(0, C, R, 0), interpolation="nearest")

    for c in range(C + 1): #竖网格线
        ax.axvline(c, color="black", lw=0.35 if c % 5 else 0.8, alpha=0.45)
    for r in range(R + 1): #横网格线
        ax.axhline(r, color="black", lw=0.35 if r % 5 else 0.8, alpha=0.45)

    #房间名
    for room in floor["rooms"]:
        rr = (room["r0"] + room["r1"] + 1) / 2
        cc = (room["c0"] + room["c1"] + 1) / 2
        ax.text(cc, rr, room["name"], ha="center", va="center", fontsize=6,
                color="#333333", bbox=dict(fc="white", ec="none", alpha=0.55, pad=1))

    if path: #完整路径、已走过、当前段
        xs = [c + .5 for _, c in path]
        ys = [r + .5 for r, _ in path]
        ax.plot(xs, ys, color="#f2b8b5", lw=2.0, ls="--", alpha=0.9, zorder=3)

        if steps and idx is not None: #走到第几段
            upto = steps[idx].end_idx
            ax.plot(xs[:upto + 1], ys[:upto + 1], color="#c0392b", lw=2.6, zorder=4)
            if steps[idx].kind != "arrive": #当前段高亮
                start_i = steps[idx].start_idx
                ax.plot(xs[start_i:upto + 1], ys[start_i:upto + 1],
                        color="#e6194b", lw=4.0, zorder=5)
            ax.scatter([xs[upto]], [ys[upto]], c="#2ecc71", s=90, #当前位置
                       edgecolors="black", linewidths=0.8, zorder=6)
        else:
            ax.plot(xs, ys, color="#e6194b", lw=2.6, zorder=4)

        ax.scatter([xs[0]], [ys[0]], marker="s", c="#2ecc71", s=60, zorder=6) #起点
        ax.scatter([xs[-1]], [ys[-1]], marker="s", c="#3498db", s=60, zorder=6) #终点
        ax.text(xs[0], ys[0] - 0.35, start_name, ha="center", fontsize=7, color="#1e8449")
        ax.text(xs[-1], ys[-1] - 0.35, goal_name, ha="center", fontsize=7, color="#1f618d")

    ax.set_xlim(0, C)
    ax.set_ylim(R, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{floor['name']}    {start_name} → {goal_name}", fontsize=10)

    handles = [Patch(fc=COLORS[i], ec="#555", label=LEGEND[i]) for i in range(8)] #图例
    handles += [Patch(fc="#e6194b", label="当前段"), Patch(fc="#c0392b", label="已走过")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1),
              fontsize=6, frameon=False)
    fig.tight_layout()
    return fig


#按楼层把路径拆成连续段
def _runs(nodes, name):
    runs, cur = [], []
    for f, r, c in nodes:
        if f == name:
            if cur and (abs(cur[-1][0] - r) + abs(cur[-1][1] - c) != 1):
                runs.append(cur)
                cur = []
            cur.append((r, c))
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


#画多层：每层一个面板
def render_multi(floors, nodes, steps, idx, start_name, goal_name):
    names = [] #只画路径经过的楼层
    for f, _, _ in nodes:
        if f not in names:
            names.append(f)
    names = sorted(names, key=lambda x: int(x.split("_")[1]) if x.split("_")[1].isdigit() else 0)
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.8), dpi=110)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names): #每层一个面板
        grid = floors[name]["grid"]
        R, C = grid.shape
        ax.imshow(grid, cmap=ListedColormap(COLORS),
                  norm=BoundaryNorm(np.arange(-.5, 8.5), 8),
                  extent=(0, C, R, 0), interpolation="nearest")
        for c in range(C + 1):
            ax.axvline(c, color="black", lw=0.35 if c % 5 else 0.8, alpha=0.45)
        for r in range(R + 1):
            ax.axhline(r, color="black", lw=0.35 if r % 5 else 0.8, alpha=0.45)
        for room in floors[name]["rooms"]:
            rr = (room["r0"] + room["r1"] + 1) / 2
            cc = (room["c0"] + room["c1"] + 1) / 2
            ax.text(cc, rr, room["name"], ha="center", va="center", fontsize=6,
                    color="#333333", bbox=dict(fc="white", ec="none", alpha=0.55, pad=1))

        for run in _runs(nodes, name): #完整路径
            if len(run) > 1:
                ax.plot([c + .5 for r, c in run], [r + .5 for r, c in run],
                        color="#f2b8b5", lw=2.0, ls="--", zorder=3)

        if steps and idx is not None: #已走过/当前段
            end = steps[idx].end_idx
            for run in _runs(nodes[:end + 1], name):
                if len(run) > 1:
                    ax.plot([c + .5 for r, c in run], [r + .5 for r, c in run],
                            color="#c0392b", lw=2.4, zorder=4)
            seg = [(r, c) for f, r, c in nodes[steps[idx].start_idx:end + 1] if f == name]
            if len(seg) > 1:
                ax.plot([c + .5 for r, c in seg], [r + .5 for r, c in seg],
                        color="#e6194b", lw=4.0, zorder=5)
            if steps[idx].kind == "vertical": #换层处画圈
                for f, r, c in (nodes[steps[idx].start_idx], nodes[end]):
                    if f == name:
                        ax.plot(c + .5, r + .5, "o", ms=10, mfc="none",
                                mec="#e6194b", mew=2, zorder=6)
            f0, r0, c0 = nodes[end]
            if f0 == name:
                ax.scatter([c0 + .5], [r0 + .5], c="#2ecc71", s=90,
                           edgecolors="black", linewidths=0.8, zorder=6)

        f0, r0, c0 = nodes[0]
        f1, r1, c1 = nodes[-1]
        if f0 == name: #起点
            ax.scatter([c0 + .5], [r0 + .5], marker="s", c="#2ecc71", s=60, zorder=6)
            ax.text(c0 + .5, r0 - 0.35, start_name, ha="center", fontsize=7, color="#1e8449")
        if f1 == name: #终点
            ax.scatter([c1 + .5], [r1 + .5], marker="s", c="#3498db", s=60, zorder=6)
            ax.text(c1 + .5, r1 - 0.35, goal_name, ha="center", fontsize=7, color="#1f618d")

        ax.set_xlim(0, C)
        ax.set_ylim(R, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name)

    fig.suptitle("多层路径（红线；圆圈 = 换层）", fontsize=11)
    fig.tight_layout()
    return fig
