# -*- coding: utf-8 -*-
"""图形界面（tkinter，Windows / Ubuntu 通用）。

两个分页分别对应：
  功能一：视频抽帧 + YOLOv8 自动标注
  功能二：按带标签图片同步清理原图
"""
from __future__ import annotations

import json
import queue
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from .cleaner import CleanConfig, apply as clean_apply, scan as clean_scan
from .processor import ExtractConfig, run_extract

SETTINGS_FILE = Path(__file__).resolve().parent.parent / ".settings.json"

FRAME_MODES = [
    ("每秒 N 张（推荐）", "fps"),
    ("每 N 帧取 1 张", "every_n_frames"),
    ("每 N 秒取 1 张", "seconds"),
]
MODE_LABEL = {d: k for d, k in FRAME_MODES}
MODE_DISPLAY = {k: d for d, k in FRAME_MODES}


def _f(var, default):
    try:
        return float(var.get())
    except Exception:
        return float(default)


def _i(var, default):
    try:
        return int(float(var.get()))
    except Exception:
        return int(default)


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("视频数据处理工具  v1.0   ——  抽帧 · 标注 · 数据清洗")
        self.root.geometry("960x760")
        self.root.minsize(860, 660)
        self._center()

        self.q: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.busy = False
        self.plan = None
        self._buttons: list[ttk.Button] = []

        self._build_vars()
        self._build_ui()
        self._load_settings()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._poll)
        self._log("就绪。功能一：选择视频文件夹 -> 设置参数 -> 开始处理。")
        self._log("提示：处理前请确认已安装 opencv-python、numpy，以及 ultralytics 或 onnxruntime。")

    # ---------- 基础 ----------
    def _center(self):
        self.root.update_idletasks()
        w, h = 960, 760
        x = (self.root.winfo_screenwidth() - w) // 2
        y = (self.root.winfo_screenheight() - h) // 2
        self.root.geometry(f"{w}x{h}+{max(0, x)}+{max(0, y)}")

    def _build_vars(self):
        s = lambda v: tk.StringVar(value=v)
        self.v_input, self.v_output = s(""), s("")
        self.v_model, self.v_classes = s(""), s("")
        self.v_frame_mode = tk.StringVar(value=FRAME_MODES[0][0])
        self.v_frame_value = s("1")
        self.v_ext = tk.StringVar(value=".jpg")
        self.v_quality = s("95")
        self.v_recursive = tk.BooleanVar(value=True)

        self.v_static_on = tk.BooleanVar(value=True)
        self.v_static_thr = s("2.0")
        self.v_static_ratio = s("0.10")
        self.v_static_samples = s("20")

        self.v_conf, self.v_iou = s("0.25"), s("0.45")
        self.v_export_txt = tk.BooleanVar(value=False)
        self.v_gpu = tk.BooleanVar(value=False)

        self.v_labeled, self.v_images = s(""), s("")
        self.v_clean_mode = tk.StringVar(value="trash")
        self.v_backup = s("")
        self.v_remove_orphan = tk.BooleanVar(value=False)

        self.fields = {
            "input": self.v_input, "output": self.v_output,
            "model": self.v_model, "classes": self.v_classes,
            "frame_mode": self.v_frame_mode, "frame_value": self.v_frame_value,
            "ext": self.v_ext, "quality": self.v_quality,
            "recursive": self.v_recursive, "static_on": self.v_static_on,
            "static_thr": self.v_static_thr, "static_ratio": self.v_static_ratio,
            "static_samples": self.v_static_samples, "conf": self.v_conf,
            "iou": self.v_iou, "export_txt": self.v_export_txt, "gpu": self.v_gpu,
            "labeled": self.v_labeled, "images": self.v_images,
            "clean_mode": self.v_clean_mode, "backup": self.v_backup,
            "remove_orphan": self.v_remove_orphan,
        }

    # ---------- UI ----------
    def _build_ui(self):
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=10, pady=(10, 6))
        self.tab1 = ttk.Frame(nb)
        self.tab2 = ttk.Frame(nb)
        nb.add(self.tab1, text=" ①  视频抽帧 & 自动标注 ")
        nb.add(self.tab2, text=" ②  同步清理原图 ")

        self._build_tab1(self.tab1)
        self._build_tab2(self.tab2)

        bottom = ttk.Frame(self.root)
        bottom.pack(fill="both", padx=10, pady=(0, 8))
        pf = ttk.Frame(bottom)
        pf.pack(fill="x", pady=(0, 4))
        self.pbar = ttk.Progressbar(pf, mode="determinate", maximum=1000)
        self.pbar.pack(side="left", fill="x", expand=True)
        self.status = ttk.Label(pf, text="就绪", width=42, anchor="w")
        self.status.pack(side="left", padx=(8, 0))

        lf = ttk.LabelFrame(bottom, text=" 运行日志 ")
        lf.pack(fill="both", expand=True)
        text_kw = dict(height=10, wrap="word", state="disabled")
        if _has_font("Consolas"):
            text_kw["font"] = ("Consolas", 9)
        self.log_text = scrolledtext.ScrolledText(lf, **text_kw)
        self.log_text.pack(fill="both", expand=True, padx=4, pady=4)
        bar = ttk.Frame(lf)
        bar.pack(fill="x", padx=4, pady=(0, 4))
        ttk.Button(bar, text="清空日志", command=self._clear_log).pack(side="right")
        ttk.Label(bar, text="提示：日志与进度在两个功能间共用").pack(side="left")

    def _build_tab1(self, parent):
        canvas = ttk.Frame(parent)
        canvas.pack(fill="both", expand=True, padx=8, pady=8)

        # 路径
        g = ttk.LabelFrame(canvas, text=" 1. 路径设置 ")
        g.pack(fill="x", pady=(0, 8))
        self._path_row(g, 0, "视频文件夹：", self.v_input, self._browse_input, dir_only=True)
        self._path_row(g, 1, "输出文件夹：", self.v_output, self._browse_output, dir_only=True)
        self._path_row(g, 2, "YOLOv8 模型：", self.v_model, self._browse_model, dir_only=False)
        self._path_row(g, 3, "类别名文件(可选)：", self.v_classes, self._browse_classes, dir_only=False)
        ttk.Label(g, text="模型留空 = 仅抽帧（labeled 中放原图副本，不画框）；支持 .pt / .onnx",
                  foreground="#666").grid(row=4, column=0, columnspan=3, sticky="w", padx=8, pady=(2, 6))

        two = ttk.Frame(canvas)
        two.pack(fill="x")
        left = ttk.LabelFrame(two, text=" 2. 抽帧设置 ")
        left.pack(side="left", fill="both", expand=True, padx=(0, 4))
        right = ttk.LabelFrame(two, text=" 3. 静止检测 ")
        right.pack(side="left", fill="both", expand=True, padx=(4, 0))

        ttk.Label(left, text="抽帧方式：").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        cb = ttk.Combobox(left, textvariable=self.v_frame_mode, state="readonly",
                          values=[d for d, _ in FRAME_MODES], width=20)
        cb.grid(row=0, column=1, sticky="w", pady=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self._update_hint())
        ttk.Label(left, text="参数 N：").grid(row=1, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(left, textvariable=self.v_frame_value, width=10).grid(row=1, column=1, sticky="w", pady=6)
        self.hint = ttk.Label(left, text="每秒抽取 1 张", foreground="#666")
        self.hint.grid(row=2, column=0, columnspan=2, sticky="w", padx=8)
        ttk.Label(left, text="图片格式：").grid(row=3, column=0, sticky="w", padx=8, pady=6)
        ttk.Combobox(left, textvariable=self.v_ext, state="readonly",
                     values=[".jpg", ".png"], width=10).grid(row=3, column=1, sticky="w", pady=6)
        ttk.Label(left, text="JPEG 质量：").grid(row=4, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(left, textvariable=self.v_quality, width=10).grid(row=4, column=1, sticky="w", pady=6)
        ttk.Checkbutton(left, text="包含子文件夹中的视频",
                        variable=self.v_recursive).grid(row=5, column=0, columnspan=2,
                                                        sticky="w", padx=8, pady=4)

        ttk.Checkbutton(right, text="启用静止检测（静止视频直接跳过）",
                        variable=self.v_static_on).grid(row=0, column=0, columnspan=2,
                                                        sticky="w", padx=8, pady=6)
        ttk.Label(right, text="平均帧差阈值：").grid(row=1, column=0, sticky="w", padx=8, pady=5)
        ttk.Entry(right, textvariable=self.v_static_thr, width=10).grid(row=1, column=1, sticky="w", pady=5)
        ttk.Label(right, text="变化帧占比阈值：").grid(row=2, column=0, sticky="w", padx=8, pady=5)
        ttk.Entry(right, textvariable=self.v_static_ratio, width=10).grid(row=2, column=1, sticky="w", pady=5)
        ttk.Label(right, text="采样帧数：").grid(row=3, column=0, sticky="w", padx=8, pady=5)
        ttk.Entry(right, textvariable=self.v_static_samples, width=10).grid(row=3, column=1, sticky="w", pady=5)
        ttk.Label(right, text="判定：平均帧差 ≤ 阈值 且 变化帧占比 ≤ 阈值 且 无突变帧\n"
                              "阈值越大越容易判为静止，调小则更保守（不易误跳过）。",
                  foreground="#666", justify="left").grid(row=4, column=0, columnspan=2,
                                                          sticky="w", padx=8, pady=(4, 6))

        # 模型与标注
        g3 = ttk.LabelFrame(canvas, text=" 4. 模型与标注 ")
        g3.pack(fill="x", pady=(8, 0))
        ttk.Label(g3, text="置信度 conf：").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(g3, textvariable=self.v_conf, width=10).grid(row=0, column=1, sticky="w", pady=6)
        ttk.Label(g3, text="NMS IoU：").grid(row=0, column=2, sticky="w", padx=8, pady=6)
        ttk.Entry(g3, textvariable=self.v_iou, width=10).grid(row=0, column=3, sticky="w", pady=6)
        ttk.Checkbutton(g3, text="同时导出 YOLO 格式 .txt 标签（额外生成 labels 文件夹）",
                        variable=self.v_export_txt).grid(row=1, column=0, columnspan=4,
                                                         sticky="w", padx=8)
        ttk.Checkbutton(g3, text="优先使用 GPU（需已配置 CUDA）",
                        variable=self.v_gpu).grid(row=2, column=0, columnspan=4,
                                                  sticky="w", padx=8, pady=(0, 6))

        # 操作
        ops = ttk.Frame(canvas)
        ops.pack(fill="x", pady=(12, 0))
        b1 = ttk.Button(ops, text="▶  开始处理", command=self.on_extract)
        b1.pack(side="left")
        self.btn_stop = ttk.Button(ops, text="■  停止", command=self.on_stop, state="disabled")
        self.btn_stop.pack(side="left", padx=8)
        b2 = ttk.Button(ops, text="打开输出文件夹", command=self._open_output)
        b2.pack(side="right")
        self._buttons += [b1, b2]
        ttk.Label(canvas, text="输出结构：<输出文件夹>/images（原图）  +  /labeled（带框图片），"
                               "两者文件名一一对应。", foreground="#666").pack(
            anchor="w", pady=(10, 0))

    def _build_tab2(self, parent):
        f = ttk.Frame(parent)
        f.pack(fill="both", expand=True, padx=8, pady=8)

        g = ttk.LabelFrame(f, text=" 1. 选择两个文件夹 ")
        g.pack(fill="x")
        self._path_row(g, 0, "带标签图片文件夹：", self.v_labeled,
                       lambda: self._browse_dir_into(self.v_labeled), dir_only=True)
        self._path_row(g, 1, "原图文件夹：", self.v_images,
                       lambda: self._browse_dir_into(self.v_images), dir_only=True)
        ttk.Label(g, text="按文件主干名（不含后缀）一一匹配。人工在「带标签图片文件夹」里删除的图片，"
                         "其对应的原图将被移除。", foreground="#666", justify="left").grid(
            row=2, column=0, columnspan=3, sticky="w", padx=8, pady=(0, 6))

        g2 = ttk.LabelFrame(f, text=" 2. 处理方式 ")
        g2.pack(fill="x", pady=(8, 0))
        ttk.Radiobutton(g2, text="移动到 _discarded 备份目录（推荐，可恢复）",
                        variable=self.v_clean_mode, value="trash").grid(
            row=0, column=0, columnspan=3, sticky="w", padx=8, pady=4)
        ttk.Radiobutton(g2, text="彻底删除（不可恢复，需二次确认）",
                        variable=self.v_clean_mode, value="delete").grid(
            row=1, column=0, columnspan=3, sticky="w", padx=8, pady=2)
        self._path_row(g2, 2, "备份根目录(可选)：", self.v_backup,
                       lambda: self._browse_dir_into(self.v_backup), dir_only=True)
        ttk.Checkbutton(g2, text="同时删除孤立的标注图（labeled 有、images 没有的）",
                        variable=self.v_remove_orphan).grid(
            row=3, column=0, columnspan=3, sticky="w", padx=8, pady=(0, 6))

        ops = ttk.Frame(f)
        ops.pack(fill="x", pady=(10, 0))
        b1 = ttk.Button(ops, text="① 扫描预览", command=self.on_scan)
        b1.pack(side="left")
        b2 = ttk.Button(ops, text="② 执行清理", command=self.on_clean)
        b2.pack(side="left", padx=8)
        self._buttons += [b1, b2]
        self.plan_label = ttk.Label(ops, text="尚未扫描", foreground="#666")
        self.plan_label.pack(side="left", padx=12)

        lf = ttk.LabelFrame(f, text=" 预览：将被移除的原图 ")
        lf.pack(fill="both", expand=True, pady=(10, 0))
        cols = ("no", "file")
        self.tree = ttk.Treeview(lf, columns=cols, show="headings", height=12)
        self.tree.heading("no", text="#")
        self.tree.heading("file", text="文件路径")
        self.tree.column("no", width=55, anchor="center", stretch=False)
        self.tree.column("file", width=760, anchor="w")
        sb = ttk.Scrollbar(lf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True, padx=(4, 0), pady=4)
        sb.pack(side="right", fill="y", pady=4)

    # ---------- 控件辅助 ----------
    def _path_row(self, parent, row, label, var, cmd, dir_only=True):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=5)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=4, pady=5)
        ttk.Button(parent, text="浏览…", width=8, command=cmd).grid(row=row, column=2, padx=4, pady=5)
        parent.grid_columnconfigure(1, weight=1)

    def _update_hint(self):
        key = MODE_LABEL.get(self.v_frame_mode.get(), "fps")
        n = self.v_frame_value.get()
        texts = {
            "fps": f"每秒抽取 {n} 张",
            "every_n_frames": f"每隔 {n} 帧取 1 张",
            "seconds": f"每隔 {n} 秒取 1 张",
        }
        self.hint.config(text=texts.get(key, ""))

    def _browse_input(self):
        self._browse_dir_into(self.v_input)

    def _browse_output(self):
        self._browse_dir_into(self.v_output)

    def _browse_dir_into(self, var):
        p = filedialog.askdirectory(title="选择文件夹")
        if p:
            var.set(p)

    def _browse_model(self):
        p = filedialog.askopenfilename(
            title="选择 YOLOv8 模型",
            filetypes=[("模型文件", "*.pt *.onnx *.engine"), ("所有文件", "*.*")],
        )
        if p:
            self.v_model.set(p)

    def _browse_classes(self):
        p = filedialog.askopenfilename(
            title="选择类别名文件（每行一个类别）",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")],
        )
        if p:
            self.v_classes.set(p)

    def _open_output(self):
        import os
        import subprocess
        p = self.v_output.get().strip()
        if not p or not Path(p).is_dir():
            messagebox.showinfo("提示", "输出文件夹尚不存在或为空")
            return
        try:
            if os.name == "nt":
                os.startfile(p)
            elif sys_platform() == "Darwin":
                subprocess.Popen(["open", p])
            else:
                subprocess.Popen(["xdg-open", p])
        except Exception as e:
            self._log(f"打开文件夹失败：{e}")

    # ---------- 日志 / 进度 / 线程 ----------
    def _log(self, msg: str):
        self.q.put(("log", str(msg), None))

    def _progress(self, ratio: float, msg: str):
        self.q.put(("progress", float(ratio), str(msg)))

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _append_log(self, msg: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _poll(self):
        try:
            while True:
                kind, a, b = self.q.get_nowait()
                if kind == "log":
                    self._append_log(a)
                elif kind == "progress":
                    self.pbar["value"] = max(0, min(1000, a * 1000))
                    self.status.config(text=a)
                elif kind == "status":
                    self.status.config(text=a)
                elif kind == "done":
                    self._set_busy(False)
                    self.pbar["value"] = 1000
                    self.status.config(text="完成")
                    self._append_log("任务结束。")
                elif kind == "error":
                    self._set_busy(False)
                    self.status.config(text="出错")
                    self._append_log("[错误] " + str(b))
                elif kind == "plan":
                    self._show_plan(a)
        except queue.Empty:
            pass
        self.root.after(80, self._poll)

    def _set_busy(self, busy: bool):
        self.busy = busy
        for b in self._buttons:
            b.configure(state="disabled" if busy else "normal")
        self.btn_stop.configure(state="normal" if busy else "disabled")

    def _run_async(self, target):
        if self.busy:
            return
        self._set_busy(True)
        self.stop_event.clear()
        self.pbar["value"] = 0

        def worker():
            try:
                target()
                self.q.put(("done", None, None))
            except Exception as e:
                self.q.put(("error", None, f"{e}\n{traceback.format_exc()}"))
        threading.Thread(target=worker, daemon=True).start()

    def on_stop(self):
        self.stop_event.set()
        self._log("已请求停止，将在当前帧后结束…")

    # ---------- 功能一 ----------
    def _build_extract_cfg(self) -> ExtractConfig:
        return ExtractConfig(
            input_dir=self.v_input.get().strip(),
            output_dir=self.v_output.get().strip(),
            model_path=self.v_model.get().strip(),
            classes_file=self.v_classes.get().strip(),
            conf=_f(self.v_conf, 0.25), iou=_f(self.v_iou, 0.45),
            use_cuda=bool(self.v_gpu.get()),
            frame_mode=MODE_LABEL.get(self.v_frame_mode.get(), "fps"),
            frame_value=max(0.001, _f(self.v_frame_value, 1.0)),
            static_check=bool(self.v_static_on.get()),
            static_threshold=max(0.0, _f(self.v_static_thr, 2.0)),
            static_change_ratio=max(0.0, min(1.0, _f(self.v_static_ratio, 0.10))),
            static_samples=max(3, _i(self.v_static_samples, 20)),
            image_ext=self.v_ext.get(), jpeg_quality=max(1, min(100, _i(self.v_quality, 95))),
            export_txt=bool(self.v_export_txt.get()), recursive=bool(self.v_recursive.get()),
        )

    def on_extract(self):
        cfg = self._build_extract_cfg()
        if not cfg.input_dir or not Path(cfg.input_dir).is_dir():
            messagebox.showwarning("参数不完整", "请先选择有效的「视频文件夹」")
            return
        if not cfg.output_dir:
            messagebox.showwarning("参数不完整", "请先选择「输出文件夹」")
            return
        if cfg.model_path and not Path(cfg.model_path).is_file():
            messagebox.showwarning("参数不完整", "模型文件不存在，请重新选择或留空")
            return

        def task():
            stats = run_extract(
                cfg, log=self._log, progress=self._progress,
                stop_event=self.stop_event,
            )
            self.q.put(("status", stats.summary, None))
        self._log("=" * 50)
        self._log("开始功能一：视频抽帧 & 自动标注")
        self._run_async(task)

    # ---------- 功能二 ----------
    def _build_clean_cfg(self) -> CleanConfig:
        return CleanConfig(
            labeled_dir=self.v_labeled.get().strip(),
            images_dir=self.v_images.get().strip(),
            mode=self.v_clean_mode.get(),
            backup_root=self.v_backup.get().strip(),
            also_remove_orphan_labels=bool(self.v_remove_orphan.get()),
        )

    def _check_clean_paths(self, cfg: CleanConfig) -> bool:
        if not cfg.labeled_dir or not Path(cfg.labeled_dir).is_dir():
            messagebox.showwarning("参数不完整", "请选择有效的「带标签图片文件夹」")
            return False
        if not cfg.images_dir or not Path(cfg.images_dir).is_dir():
            messagebox.showwarning("参数不完整", "请选择有效的「原图文件夹」")
            return False
        if Path(cfg.labeled_dir).resolve() == Path(cfg.images_dir).resolve():
            messagebox.showerror("参数错误", "两个文件夹不能是同一个目录")
            return False
        return True

    def on_scan(self):
        cfg = self._build_clean_cfg()
        if not self._check_clean_paths(cfg):
            return
        self.plan = clean_scan(cfg)
        self.q.put(("plan", self.plan, None))
        self._log("=" * 50)
        self._log("扫描完成：" + self.plan.summary)
        if self.plan.orphan_labeled:
            self._log(f"注意：发现 {len(self.plan.orphan_labeled)} 张孤立标注图"
                      f"（labeled 有、images 无），默认不会动它们。")

    def _show_plan(self, plan):
        self.plan = plan
        for item in self.tree.get_children():
            self.tree.delete(item)
        for i, f in enumerate(plan.to_remove[:3000], start=1):
            self.tree.insert("", "end", values=(i, str(f)))
        if len(plan.to_remove) > 3000:
            self.tree.insert("", "end", values=("…", f"仅显示前 3000 条，共 {len(plan.to_remove)} 条"))
        self.plan_label.config(text=plan.summary)

    def on_clean(self):
        cfg = self._build_clean_cfg()
        if not self._check_clean_paths(cfg):
            return
        plan = clean_scan(cfg)   # 重新扫描，避免界面预览后文件被改动
        self.q.put(("plan", plan, None))
        if not plan.to_remove:
            messagebox.showinfo("无需清理", "两个文件夹已经一一对应，没有需要移除的原图。")
            return

        mode_txt = "移动到 _discarded 备份目录" if cfg.mode == "trash" else "彻底删除（不可恢复）"
        msg = (
            f"⚠️ 即将处理 {len(plan.to_remove)} 张原图，保留 {len(plan.kept)} 张。\n\n"
            f"处理方式：{mode_txt}\n"
            f"带标签图片：{plan.labeled_count} 张\n"
            f"原图：{plan.images_count} 张\n"
            f"孤立标注图：{len(plan.orphan_labeled)} 张\n\n"
            "具体文件已在下方预览列表中列出，请确认后再继续。"
        )
        if not messagebox.askyesno("确认清理", msg):
            return
        if cfg.mode == "delete":
            if not messagebox.askyesno(
                "二次确认",
                f"⚠️ 此操作非常危险，可能导致不可逆的数据丢失！\n\n"
                f"将永久删除 {len(plan.to_remove)} 张原图，无法恢复。\n"
                "建议改用「移动到备份目录」。确定继续吗？",
            ):
                return

        def task():
            stats = clean_apply(plan, cfg, log=self._log)
            self.q.put(("status", f"清理完成：移除 {stats['removed']} 张，"
                                  f"保留 {len(plan.kept)} 张", None))
            self.q.put(("plan", clean_scan(cfg), None))
        self._log("=" * 50)
        self._log(f"开始功能二：{mode_txt}")
        self._run_async(task)

    # ---------- 设置持久化 ----------
    def _save_settings(self):
        try:
            data = {}
            for k, v in self.fields.items():
                try:
                    data[k] = v.get()
                except Exception:
                    pass
            SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        except Exception:
            pass

    def _load_settings(self):
        try:
            if SETTINGS_FILE.is_file():
                data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                for k, v in data.items():
                    if k in self.fields:
                        self.fields[k].set(v)
        except Exception:
            pass
        self._update_hint()

    def _on_close(self):
        self._save_settings()
        self.root.destroy()


def sys_platform():
    import sys
    return sys.platform


def _has_font(name: str) -> bool:
    try:
        from tkinter import font as tkfont
        return name.lower() in {f.lower() for f in tkfont.families()}
    except Exception:
        return False


def launch():
    root = tk.Tk()
    try:
        from tkinter import font as tkfont
        tkfont.nametofont("TkDefaultFont").configure(size=10)
        tkfont.nametofont("TkTextFont").configure(size=10)
    except Exception:
        pass
    App(root)
    root.mainloop()
