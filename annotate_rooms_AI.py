# -*- coding: utf-8 -*-
"""房间标注工具：在标准网格上框选教室、命名，导出 rooms.json。

配套 1111_fixed.py 生成的 std_all/*.npz 使用。

用法
----
    python annotate_rooms.py --dir std_all
    python annotate_rooms.py --npz std_all/A_1.npz
    python annotate_rooms.py --dir std_all --names names.txt

操作
----
    第一次左键   房间一个角
    第二次左键   对角，弹窗输名字（回车接受）
    t            加楼梯：输入编号（S1/S2...），左键点格子，Esc 退出
    Esc          取消当前第一个角点；楼梯模式下退出楼梯模式
    u            撤销上一个房间
    n            给最后一个房间改名
    s            保存
    [ / ]        上一张 / 下一张（自动保存）
    q            保存并退出

输出
----
    与 npz 同目录：A_1_rooms.json
    每间房含 r0,c0,r1,c1、doors（靠走廊的边格）、door（主门格）。
    与 npz 同目录：stairs.json（手动楼梯格，按楼栋/编号/楼层组织）。
"""

import argparse
import json
from pathlib import Path

import numpy as np

# 与 1111_fixed.py 的 NEW 完全一致
COLORS = ["#000000", "#ffffff", "#8a8b89", "#6dcbef",
          "#ec6f37", "#cc4031", "#ccda51", "#5b5b5b"]
NAMES_CN = ["中庭", "教室", "走廊", "楼梯", "休息室", "出入口", "未知", "深灰"]


def load_names(path):
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def find_doors(room, grid, corridor=2):
    """教室范围内、四邻接有走廊的格子。"""
    H, W = grid.shape
    out = []
    for r in range(room["r0"], room["r1"] + 1):
        for c in range(room["c0"], room["c1"] + 1):
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W and grid[rr, cc] == corridor:
                    out.append([r, c])
                    break
    return out


def primary_door(doors, room):
    if not doors:
        return None
    cr = (room["r0"] + room["r1"]) / 2
    cc = (room["c0"] + room["c1"]) / 2
    return min(doors, key=lambda d: (d[0] - cr) ** 2 + (d[1] - cc) ** 2)


STAIR = 3
CORRIDOR = 2


def choose_entry(cells, grid):
    """从一组楼梯格里选一个入口：优先挨着走廊，其次靠近中心。"""
    if not cells:
        return None
    H, W = grid.shape
    rs = [r for r, c in cells]
    cs = [c for r, c in cells]
    cr, cc = sum(rs) / len(rs), sum(cs) / len(cs)

    def score(rc):
        r, c = rc
        near = 0
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cxx = r + dr, c + dc
            if 0 <= rr < H and 0 <= cxx < W and grid[rr, cxx] == CORRIDOR:
                near += 1
        return (-near, abs(r - cr) + abs(c - cc))

    return [int(v) for v in min(cells, key=score)]


class Annotator:
    def __init__(self, files, start=0, names=None):
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
        from matplotlib.patches import Rectangle

        matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        self.plt = plt
        self.Rectangle = Rectangle
        self.cmap = ListedColormap(COLORS)
        self.norm = BoundaryNorm(np.arange(-0.5, 8.5), 8)

        self.files = list(files)
        self.idx = start
        self.names = names or []
        self.rooms = []
        self.first = None
        self.grid = None
        self.C = self.R = self.S = 0
        self.npz_path = None
        self.stairs = {}
        self.stair_cells = {}
        self.stair_orig = {}
        self.stair_history = []
        self.stair_mode = None
        self.grid_dirty = False
        self.stairs_dirty = False

        self.fig, self.ax = plt.subplots(figsize=(12, 6.5), dpi=110)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_move)
        self.load(start)
        plt.show()

    # ---------- 数据 ----------
    def json_path(self):
        return self.npz_path.with_name(self.npz_path.stem + "_rooms.json")

    def stairs_path(self):
        return self.npz_path.with_name("stairs.json")

    def group(self):
        return self.npz_path.stem.split("_")[0]

    def load_stairs(self):
        """把 stairs.json 里当前楼层的楼梯格读进来，并画到网格上。"""
        self.stair_cells = {}
        self.stair_orig = {}
        self.grid_dirty = False
        self.stairs_dirty = False
        p = self.stairs_path()
        if not p.exists():
            raise SystemExit(f"缺少楼梯表 {p}，请先准备 stairs.json")
        self.stairs = json.loads(p.read_text(encoding="utf-8"))
        g = self.group()
        self.stairs.setdefault(g, {})
        fname = self.npz_path.stem
        for sid, info in self.stairs[g].items():
            cells = info.get("cells", {}).get(fname)
            if not cells and info.get("entries", {}).get(fname):
                cells = [info["entries"][fname]]
            if not cells:
                continue
            cur = set()
            for cell in cells:
                r, c = int(cell[0]), int(cell[1])
                if 0 <= r < self.R and 0 <= c < self.C:
                    if self.grid[r, c] != STAIR:
                        self.stair_orig[(r, c)] = int(self.grid[r, c])
                        self.grid[r, c] = STAIR
                    cur.add((r, c))
            if cur:
                self.stair_cells[sid] = cur

    def save_stairs(self):
        """把当前楼层的楼梯格写回 stairs.json。"""
        g = self.group()
        fname = self.npz_path.stem
        self.stairs.setdefault(g, {})
        for sid, cells in sorted(self.stair_cells.items()):
            cells = sorted(cells)
            info = self.stairs[g].setdefault(sid, {})
            info.setdefault("cells", {})[fname] = [list(c) for c in cells]
            info.setdefault("entries", {})[fname] = choose_entry(cells, self.grid)
        # 本层被删空的楼梯
        for sid, info in list(self.stairs[g].items()):
            if sid in self.stair_cells:
                continue
            info.get("cells", {}).pop(fname, None)
            info.get("entries", {}).pop(fname, None)
            if not info.get("cells") and not info.get("entries"):
                del self.stairs[g][sid]
        self.stairs_path().write_text(
            json.dumps(self.stairs, ensure_ascii=False, indent=2), encoding="utf-8")
        self.stairs_dirty = False

    def next_stair_id(self):
        used = set(self.stairs.get(self.group(), {})) | set(self.stair_cells)
        k = 1
        while f"S{k}" in used:
            k += 1
        return f"S{k}"

    def ask_stair_id(self):
        default = self.next_stair_id()
        try:
            from tkinter import simpledialog
            v = simpledialog.askstring("楼梯编号", "输入楼梯编号（如 S1）：",
                                       initialvalue=default)
            if v is None:
                return None
            return (v or "").strip() or default
        except Exception:
            return default

    def toggle_stair(self, r, c):
        sid = self.stair_mode
        if not sid:
            return
        cells = self.stair_cells.setdefault(sid, set())
        if (r, c) in cells:
            cells.remove((r, c))
            old = self.stair_orig.pop((r, c), CORRIDOR)
            self.grid[r, c] = CORRIDOR if old == STAIR else old
        else:
            old = int(self.grid[r, c])
            self.stair_orig[(r, c)] = old
            cells.add((r, c))
            self.grid[r, c] = STAIR
            self.stair_history.append((sid, r, c, old))
        self.grid_dirty = True
        self.stairs_dirty = True
        self.redraw()

    def load(self, idx):
        self.idx = idx % len(self.files)
        self.npz_path = Path(self.files[self.idx])
        z = np.load(self.npz_path)
        self.grid = z["grid"]
        self.R, self.C = self.grid.shape
        self.S = int(z["S"]) if "S" in z else 32
        self.rooms = []
        self.first = None
        self.stair_mode = None
        self.stair_history = []
        self.load_stairs()
        jp = self.json_path()
        if jp.exists():
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                self.rooms = data.get("rooms", [])
            except Exception as e:
                print("读取已有标注失败:", e)
        self.redraw()
        print(f"[{self.idx + 1}/{len(self.files)}] {self.npz_path.name}  {self.C}x{self.R}  已有 {len(self.rooms)} 间")

    def save(self, silent=False):
        clean = []
        for room in self.rooms:
            doors = find_doors(room, self.grid)
            room["doors"] = doors
            room["door"] = primary_door(doors, room)
            clean.append(room)
            if not doors and not silent:
                print(f"警告：{room['name']} 没有靠走廊的门格，检查一下框选范围")
        data = {"npz": self.npz_path.name, "C": self.C, "R": self.R, "S": self.S,
                "rooms": clean}
        self.json_path().write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
        self.save_stairs()
        if self.grid_dirty:
            np.savez(self.npz_path, grid=self.grid, C=self.C, R=self.R, S=self.S)
            self.grid_dirty = False
        if not silent:
            print("已保存:", self.json_path(), f"({len(clean)} 间)，"
                  f"楼梯 {len(self.stair_cells)} 部")

    # ---------- 绘制 ----------
    def redraw(self, hover=None):
        ax = self.ax
        ax.clear()
        ax.imshow(self.grid, cmap=self.cmap, norm=self.norm,
                  extent=(0, self.C, self.R, 0), interpolation="nearest")
        for c in range(self.C + 1):
            ax.axvline(c, color="black", lw=0.5 if c % 5 else 0.9, alpha=0.55)
        for r in range(self.R + 1):
            ax.axhline(r, color="black", lw=0.5 if r % 5 else 0.9, alpha=0.55)
        for room in self.rooms:
            x0, y0 = room["c0"], room["r0"]
            w = room["c1"] - room["c0"] + 1
            h = room["r1"] - room["r0"] + 1
            ax.add_patch(self.Rectangle((x0, y0), w, h, fill=False,
                                            edgecolor="#e6194b", lw=2))
            ax.text(x0 + 0.1, y0 + 0.25, room["name"], color="#b30000",
                    fontsize=9, fontweight="bold",
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
            if room.get("door"):
                dr, dc = room["door"]
                ax.plot(dc + 0.5, dr + 0.5, "o", ms=6, mfc="#00bcd4",
                        mec="black", mew=0.8)
        for sid, cells in self.stair_cells.items():
            for r, c in cells:
                ax.add_patch(self.Rectangle((c, r), 1, 1, fill=False,
                                            edgecolor="#1565c0", lw=1.8))
            e = choose_entry(cells, self.grid)
            if e:
                ax.text(e[1] + 0.5, e[0] + 0.5, sid, color="#0d47a1",
                        fontsize=8, ha="center", va="center",
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
        if self.first:
            r, c = self.first
            ax.plot(c + 0.5, r + 0.5, "x", ms=12, color="#e6194b", mew=2)
        ax.set_xlim(0, self.C)
        ax.set_ylim(self.R, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        self.set_title(hover)
        self.fig.canvas.draw_idle()

    def set_title(self, hover=None):
        t = f"{self.npz_path.name}  [{self.idx + 1}/{len(self.files)}]  " \
            f"{self.C}x{self.R}  已标 {len(self.rooms)} 间  " \
            f"楼梯 {len(self.stair_cells)} 部"
        if self.stair_mode:
            t += f"   [楼梯模式 {self.stair_mode}] 左键加/删  Esc 退出  u 撤销"
        elif hover:
            t += f"   当前 ({hover[0]}, {hover[1]})"
        else:
            t += "   左键框房间 | t 楼梯 | u 撤销  n 改名  s 保存  [ ] 切换  q 退出"
        self.ax.set_title(t, fontsize=9)

    # ---------- 交互 ----------
    def cell(self, event):
        if event.xdata is None or event.ydata is None:
            return None
        c = min(self.C - 1, max(0, int(event.xdata)))
        r = min(self.R - 1, max(0, int(event.ydata)))
        return r, c

    def on_move(self, event):
        rc = self.cell(event)
        if rc:
            self.set_title(rc)
            self.fig.canvas.draw_idle()

    def next_name(self):
        used = {r["name"] for r in self.rooms}
        for n in self.names:
            if n not in used:
                return n
        return f"room_{len(self.rooms) + 1}"

    def ask_name(self, default):
        try:
            from tkinter import simpledialog
            v = simpledialog.askstring("房间名", "输入房间名（回车用默认）：",
                                       initialvalue=default)
            return (v or "").strip() or default
        except Exception:
            return default

    def on_click(self, event):
        rc = self.cell(event)
        if rc is None:
            return
        r, c = rc
        if self.stair_mode:
            self.toggle_stair(r, c)
            return
        if self.first is None:
            self.first = (r, c)
            self.redraw((r, c))
            return
        r0, c0 = self.first
        r0, r1 = sorted((r0, r))
        c0, c1 = sorted((c0, c))
        name = self.ask_name(self.next_name())
        used = {r["name"] for r in self.rooms}
        base, k = name, 2
        while name in used:
            name = f"{base}_{k}"
            k += 1
        room = {"name": name, "r0": r0, "c0": c0, "r1": r1, "c1": c1}
        room["doors"] = find_doors(room, self.grid)
        room["door"] = primary_door(room["doors"], room)
        self.rooms.append(room)
        self.first = None
        if not room["doors"]:
            print(f"警告：{name} 没有靠走廊的门格")
        print(f"添加 {name}: ({r0},{c0})-({r1},{c1}) 门格 {room['doors']}")
        self.redraw()

    def on_key(self, event):
        k = event.key
        if k == "escape":
            if self.stair_mode:
                self.stair_mode = None
            else:
                self.first = None
            self.redraw()
        elif k == "t":
            sid = self.ask_stair_id()
            if sid:
                self.stair_mode = sid
                self.redraw()
        elif k == "u" and self.stair_mode:
            if self.stair_history:
                sid, r, c, old = self.stair_history.pop()
                self.stair_cells.get(sid, set()).discard((r, c))
                self.grid[r, c] = old
                self.stair_orig.pop((r, c), None)
                self.grid_dirty = True
                self.stairs_dirty = True
            self.redraw()
        elif k == "u" and self.rooms:
            self.rooms.pop()
            self.first = None
            self.redraw()
        elif k == "n" and self.rooms:
            self.rooms[-1]["name"] = self.ask_name(self.rooms[-1]["name"])
            self.redraw()
        elif k == "s":
            self.save()
        elif k == "]":
            self.save(silent=True)
            self.load(self.idx + 1)
        elif k == "[":
            self.save(silent=True)
            self.load(self.idx - 1)
        elif k == "q":
            self.save(silent=True)
            self.plt.close(self.fig)


def run_demo(npz_path, out_dir):
    """无界面自检：随便找两块白色区域，跑通保存和门格计算。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Rectangle

    z = np.load(npz_path)
    grid = z["grid"]
    R, C = grid.shape
    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
    ax.imshow(grid, cmap=ListedColormap(COLORS),
              norm=BoundaryNorm(np.arange(-0.5, 8.5), 8),
              extent=(0, C, R, 0), interpolation="nearest")
    ax.set_xlim(0, C); ax.set_ylim(R, 0); ax.set_xticks([]); ax.set_yticks([])

    cells = np.argwhere(grid == 1)
    rooms = []
    for k, (rr, cc) in enumerate(cells[::max(1, len(cells) // 2)][:2]):
        r0, c0 = int(rr), int(cc)
        r1, c1 = min(R - 1, r0 + 1), min(C - 1, c0 + 1)
        room = {"name": f"demo_{k + 1}", "r0": r0, "c0": c0, "r1": r1, "c1": c1}
        room["doors"] = find_doors(room, grid)
        room["door"] = primary_door(room["doors"], room)
        rooms.append(room)
        ax.add_patch(Rectangle((c0, r0), c1 - c0 + 1, r1 - r0 + 1,
                                   fill=False, edgecolor="#e6194b", lw=2))
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "demo_annotate.png"
    fig.savefig(png, bbox_inches="tight"); plt.close(fig)
    data = {"npz": Path(npz_path).name, "C": C, "R": R, "S": int(z["S"]) if "S" in z else 32,
            "rooms": rooms}
    js = out_dir / "demo_annotate.json"
    js.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("demo saved:", png, js)
    for room in rooms:
        print(room["name"], "doors:", room["doors"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", help="只标一张")
    ap.add_argument("--dir", help="标一个目录下的所有 npz")
    ap.add_argument("--names", help="名字队列，一行一个")
    ap.add_argument("--demo", action="store_true", help="无界面自检")
    args = ap.parse_args()

    if args.npz:
        files = [Path(args.npz)]
    else:
        d = Path(args.dir) if args.dir else Path(__file__).resolve().parent.parent / "std_all"
        files = sorted(d.glob("*.npz"))
    if not files:
        raise SystemExit("没找到 npz，检查 --npz / --dir")

    if args.demo:
        run_demo(files[0], Path(files[0]).parent / "demo_out")
        return

    names_path = args.names
    if not names_path:
        for cand in (Path(__file__).parent / "names.txt", Path(files[0]).parent / "names.txt"):
            if cand.exists():
                names_path = cand
                break
    Annotator(files, 0, load_names(names_path))


if __name__ == "__main__":
    main()
