# -*- coding: utf-8 -*-
"""人工复核 + 在线标注的数据层（标签统一为 YOLO 格式）。

目录约定（以输出文件夹为根）：

    <output>/images/<name>.jpg     原图
    <output>/labeled/<name>.jpg    带检测框图
    <output>/labels/<name>.txt     YOLO 标签：cls cx cy w h（全部归一化到 0~1）
    <output>/labels/classes.txt    类别表，行号即类别 ID（与 labelImg 一致）
    <output>/infer_label/<name>.txt   v1.4.13 推理结果 txt（YOLO 格式，类别 ID）
    <output>/infer_label/classes.txt  v1.4.15 推理类别表，行号即类别 ID

标签放在独立的 labels/ 目录，和 labelImg 的「YOLO 模式」保存结果完全一致：
把 labels/ 与 images/ 一起交给训练脚本即可直接使用，也不再往 images/ 里写
.xml / .txt 混着图片。

所有路径都经过 safe_file() / safe_label() 严格限制在输出目录的
images/、labeled/、labels/ 之内，防止通过 HTTP 参数进行目录穿越。
"""
from __future__ import annotations

import os
from pathlib import Path

from .utils import IMAGE_EXTS, list_images

LABEL_DIR = "labels"
CLASS_FILE = "classes.txt"
DEFAULT_CLASSES = ["object"]

# v1.4.15 推理结果目录：infer_label/*.txt（YOLO 类别 ID）+ classes.txt（类别表）
INFER_LABEL_DIR = "infer_label"

_KINDS = {"images": "images", "labeled": "labeled"}


# ---------------------------------------------------------------- 路径安全
def resolve_output(output: str) -> Path:
    p = Path(output or "")
    if not p.is_dir():
        raise ValueError("输出文件夹不存在，请先完成抽帧")
    return p.resolve()


def safe_file(output: str, kind: str, name: str) -> Path:
    """把 (输出目录, 子目录类型, 纯文件名) 解析为受限路径，防目录穿越。"""
    root = resolve_output(output)
    if kind not in _KINDS:
        raise ValueError("非法的目录类型")
    n = str(name or "")
    if (not n or n in (".", "..") or n.startswith(".")
            or "/" in n or "\\" in n or "\x00" in n
            or Path(n).name != n):
        raise ValueError("非法文件名")
    base = (root / _KINDS[kind]).resolve()
    target = (base / n).resolve()
    if target.parent != base:
        raise ValueError("路径越界")
    return target


def safe_label(output: str, name: str) -> Path:
    """labels/<stem>.txt 的受限路径（目录不存在时按需创建交给调用方）。"""
    n = str(name or "")
    if (not n or n in (".", "..") or n.startswith(".")
            or "/" in n or "\\" in n or "\x00" in n
            or Path(n).name != n):
        raise ValueError("非法文件名")
    return safe_label_dir(output) / (Path(n).stem + ".txt")


def safe_label_dir(output: str) -> Path:
    root = resolve_output(output)
    base = (root / LABEL_DIR).resolve()
    if base.parent != root:
        raise ValueError("路径越界")
    return base


def safe_infer_dir(output: str) -> Path:
    """v1.4.15：infer_label/ 的受限路径（目录不存在时不创建，交给调用方判断）。"""
    root = resolve_output(output)
    base = (root / INFER_LABEL_DIR).resolve()
    if base.parent != root:
        raise ValueError("路径越界")
    return base


def _image_name(name: str) -> str:
    n = str(name or "")
    if Path(n).name != n or "/" in n or "\\" in n or n.startswith("."):
        raise ValueError("非法图片名")
    if Path(n).suffix.lower() not in IMAGE_EXTS:
        raise ValueError("只允许图片文件名")
    return n


# ---------------------------------------------------------------- 图片索引
def list_index(output: str, view: str = "labeled") -> dict:
    """返回文件夹里全部图片名 + 已标注 / 负样本集合。

    性能：两目录各一次 os.scandir，用 DirEntry 自带的缓存 stat 判断，
    不再对每张图片单独做 is_file() / read_text()。几万张图片也能秒级返回。
    """
    import os
    root = resolve_output(output)
    view = view if view in _KINDS else "labeled"
    primary = root / _KINDS[view]
    if not primary.is_dir() and view == "labeled":
        primary, view = root / "images", "images"
    names: list[str] = []
    try:
        with os.scandir(primary) as it:
            for e in it:
                if e.name.startswith(".") or not e.is_file():
                    continue
                if Path(e.name).suffix.lower() in IMAGE_EXTS:
                    names.append(e.name)
    except (FileNotFoundError, NotADirectoryError):
        names = []
    names.sort()

    labels_dir = root / LABEL_DIR
    txt: dict[str, os.DirEntry] = {}
    try:
        with os.scandir(labels_dir) as it:
            txt = {e.name: e for e in it
                   if e.is_file() and e.name.lower().endswith(".txt")
                   and e.name.lower() != CLASS_FILE.lower()}
    except (FileNotFoundError, NotADirectoryError):
        txt = {}
    annotated, negative = [], []
    for n in names:
        stem = Path(n).stem
        e = txt.get(stem + ".txt")
        if e is None:
            continue
        annotated.append(stem)
        try:
            sz = e.stat().st_size
            if sz == 0:
                negative.append(stem)          # 空 txt = 负样本（无目标）
            elif sz <= 8:
                # 兼容只写了空白字符的手工空标签
                try:
                    if not Path(e.path).read_text(encoding="utf-8", errors="ignore").strip():
                        negative.append(stem)
                except Exception:
                    pass
        except Exception:
            pass
    return {
        "ok": True,
        "output": str(root),
        "view": view,
        "labels": str(labels_dir),
        "total": len(names),
        "names": names,
        "annotated": annotated,
        "negative": negative,
    }


def read_image_bytes(path: Path) -> tuple[bytes | None, str]:
    ext = path.suffix.lower()
    ctype = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".bmp": "image/bmp", ".webp": "image/webp",
        ".tif": "image/tiff", ".tiff": "image/tiff",
    }.get(ext, "image/jpeg")
    try:
        return path.read_bytes(), ctype
    except Exception:
        return None, ctype


def delete_items(output: str, names) -> dict:
    """彻底删除选中的图片：同步移除 labeled/、images/ 与 labels/ 里的同名标签。"""
    removed = {"images": 0, "labeled": 0, "yolo": 0, "failed": 0}
    errors: list[str] = []
    for raw in (names or []):
        try:
            name = _image_name(raw)
        except Exception as e:
            removed["failed"] += 1
            errors.append(f"{raw}: {e}")
            continue
        targets = (
            ("images", safe_file(output, "images", name)),
            ("labeled", safe_file(output, "labeled", name)),
            ("yolo", safe_label(output, name)),
        )
        for key, p in targets:
            try:
                if p.is_file():
                    p.unlink()
                    removed[key] += 1
            except Exception as e:
                removed["failed"] += 1
                errors.append(f"{name}: {e}")
    return {"ok": True, "removed": removed, "errors": errors[:10]}


def mark_negative(output: str, names) -> dict:
    """一键标记负样本：写入空的 labels/<stem>.txt（YOLO 标准空标签）。

    空 txt 表示该图片中没有任何目标，训练时即为负样本。相比逐张画框后保存，
    这里一次请求可批量写盘，且不需要先加载图片。
    """
    done, failed, errors = 0, 0, []
    label_dir = safe_label_dir(output)
    label_dir.mkdir(parents=True, exist_ok=True)
    for raw in (names or []):
        try:
            p = safe_label(output, _image_name(raw))
            p.write_text("", encoding="utf-8")
            done += 1
        except Exception as e:
            failed += 1
            errors.append(f"{raw}: {e}")
    return {"ok": True, "negative": done, "failed": failed, "errors": errors[:10]}


# ---------------------------------------------------------------- 类别表
def _dedup(items) -> list[str]:
    out, seen = [], set()
    for c in items or []:
        n = str(c).strip()
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def load_classes(output: str, fallback=None) -> list[str]:
    """读取 labels/classes.txt；不存在时退回模型内置类别，最后退回 ['object']。

    fallback 由后端按「界面类别文件 > 模型同目录 txt > ONNX 内置 names」准备，
    这样在线标注的类别 ID 与自动检测框的类别 ID 天然对齐。
    """
    fb = _dedup(fallback)
    try:
        p = safe_label_dir(output) / CLASS_FILE
    except ValueError:
        return fb or list(DEFAULT_CLASSES)
    if not p.is_file():
        return fb or list(DEFAULT_CLASSES)
    try:
        names = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()]
    except Exception:
        return fb or list(DEFAULT_CLASSES)
    return _dedup(names) or fb or list(DEFAULT_CLASSES)


def save_classes(output: str, classes) -> list[str]:
    out, seen = [], set()
    for c in (classes or []):
        n = str(c).strip()
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    if not out:
        out = list(DEFAULT_CLASSES)
    p = safe_label_dir(output) / CLASS_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------- 类别分组（v1.2）
# 类别 ID 由 labels/classes.txt 的行号决定。为了让「自建类别可删除」且不破坏
# 已保存的 YOLO 标签，删除时把该行替换为占位符（ID 稳定、无需重写任何 txt），
# 界面不再显示占位类别。自建类别的槽位记录在 labels/custom_classes.json。
CUSTOM_FILE = "custom_classes.json"
SLOT_PREFIX = "__unused_"


def _load_slots(output: str) -> list[dict]:
    """读取自建类别槽位 [{index, name}]。文件不存在时返回空列表。"""
    import json
    try:
        p = safe_label_dir(output) / CUSTOM_FILE
        if not p.is_file():
            return []
        d = json.loads(p.read_text(encoding="utf-8"))
        slots = d.get("slots") if isinstance(d, dict) else None
        if not isinstance(slots, list):
            return []
        out = []
        for s in slots:
            if not isinstance(s, dict):
                continue
            i = s.get("index")
            if isinstance(i, int) and not isinstance(i, bool) and i >= 0:
                out.append({"index": i, "name": str(s.get("name") or "")})
        return out
    except Exception:
        return []


def _save_slots(output: str, slots: list[dict]) -> None:
    import json
    p = safe_label_dir(output) / CUSTOM_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"slots": slots}, ensure_ascii=False), encoding="utf-8")


def load_class_groups(output: str, fallback=None, editable_all: bool = False) -> dict:
    """返回 {classes(完整, 含占位), base_classes(模型内置, 只读), custom_classes(自建)}。

    classes 保留占位行，供 YOLO 的 cls ID 直接索引，保证标签不会错位。
    v1.15.6：editable_all=True（无模型来源）时，所有非占位类别都归入 custom，
    这样兜底的 object（及无模型时 classes.txt 里的类别）也能改名 / 删除。
    """
    full = load_classes(output, fallback)
    custom = []
    for s in _load_slots(output):
        i = s["index"]
        if i < len(full) and full[i] and not str(full[i]).startswith(SLOT_PREFIX):
            custom.append({"index": i, "name": str(full[i])})
    ci = {c["index"] for c in custom}
    if editable_all:
        for i, n in enumerate(full):
            if i not in ci and n and not str(n).startswith(SLOT_PREFIX):
                custom.append({"index": i, "name": str(n)})
        ci = {c["index"] for c in custom}
    base = [n for i, n in enumerate(full)
            if i not in ci and not str(n).startswith(SLOT_PREFIX)]
    return {"classes": full, "base_classes": base, "custom_classes": custom}


def update_custom_classes(output: str, action: str,
                          name: str = "", index=None,
                          editable_all: bool = False) -> dict:
    """新增 / 重命名 / 删除自建类别（模型内置类别始终不可编辑）。
    v1.15.6：editable_all=True（无模型来源）时，兜底类别也允许改名 / 删除。
    """
    g = load_class_groups(output, editable_all=editable_all)
    full = list(g["classes"])
    slots = list(g["custom_classes"])
    action = str(action or "")

    if action == "add":
        n = str(name or "").strip()
        if not n:
            raise ValueError("类别名不能为空")
        if n.startswith(SLOT_PREFIX):
            raise ValueError("类别名不能使用保留前缀")
        if n in full:
            raise ValueError("类别已存在：" + n)
        full.append(n)
        slots.append({"index": len(full) - 1, "name": n})
    elif action in ("rename", "delete"):
        try:
            i = int(index)
        except Exception:
            raise ValueError("类别索引无效")
        hit = next((s for s in slots if s["index"] == i), None)
        if not hit:
            raise ValueError("只能操作自建类别，模型内置类别不可编辑 / 删除")
        if action == "rename":
            n = str(name or "").strip()
            if not n:
                raise ValueError("类别名不能为空")
            if n.startswith(SLOT_PREFIX):
                raise ValueError("类别名不能使用保留前缀")
            if n in full and full.index(n) != i:
                raise ValueError("类别名已存在：" + n)
            full[i] = n
        else:
            full[i] = SLOT_PREFIX + str(i)      # 占位：ID 不变，标签不错位
            slots = [s for s in slots if s["index"] != i]
    else:
        raise ValueError("未知操作：" + action)

    saved = save_classes(output, full)
    slots = [{"index": s["index"],
              "name": saved[s["index"]] if s["index"] < len(saved) else s["name"]}
             for s in slots if s["index"] < len(saved)]
    _save_slots(output, slots)
    return {"ok": True, **load_class_groups(output, editable_all=editable_all)}


def clear_negatives(output: str) -> dict:
    """删除 labels/ 里所有空 txt（负样本），保留有内容的标注。"""
    import os
    d = safe_label_dir(output)
    if not d.is_dir():
        return {"ok": True, "cleared": 0, "failed": 0, "errors": []}
    cleared, failed = 0, []
    try:
        with os.scandir(d) as it:
            entries = [e for e in it
                       if e.is_file() and e.name.lower().endswith(".txt")
                       and e.name.lower() != CLASS_FILE.lower()]
    except Exception as e:
        raise ValueError("无法读取 labels/：" + str(e))
    for e in entries:
        try:
            sz = e.stat().st_size
            empty = sz == 0
            if not empty and sz <= 8:
                try:
                    empty = not Path(e.path).read_text(
                        encoding="utf-8", errors="ignore").strip()
                except Exception:
                    empty = False
            if empty:
                Path(e.path).unlink()
                cleared += 1
        except Exception as ex:
            failed.append(e.name + ": " + str(ex))
    return {"ok": True, "cleared": cleared, "failed": len(failed),
            "errors": failed[:10]}


# ---------------------------------------------------------------- YOLO 标签
def _num(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def load_yolo(output: str, name: str, fallback=None) -> dict:
    """读取 labels/<stem>.txt，返回归一化坐标（前端按原图尺寸换算成像素）。"""
    stem = Path(_image_name(name)).stem
    p = safe_label(output, name)
    classes = load_classes(output, fallback)
    if not p.is_file():
        return {"ok": True, "exists": False, "boxes": [], "classes": classes,
                "txt": str(p)}
    boxes: list[dict] = []
    bad = 0
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except Exception as e:
        return {"ok": True, "exists": True, "boxes": [], "classes": classes,
                "txt": str(p), "error": f"标签读取失败：{e}"}
    for ln in lines:
        parts = ln.split()
        if not parts:
            continue
        if len(parts) != 5:
            bad += 1
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (_num(x) for x in parts[1:5])
        except Exception:
            bad += 1
            continue
        # v1.4：同时返回类别名称，前端框上标签直接显示名称（自建类别也一样），
        # 不再靠 classes[cls] 猜名称，避免类别表变动后出现「标签不一致」。
        cname = classes[cls] if 0 <= cls < len(classes) else ""
        if cname.startswith(SLOT_PREFIX):
            cname = ""          # 已删除的自建类别占位行，交给前端兜底显示
        boxes.append({"cls": cls, "cx": cx, "cy": cy, "w": w, "h": h,
                      "name": cname})
    return {"ok": True, "exists": True, "boxes": boxes, "classes": classes,
            "txt": str(p), "bad_lines": bad}


def label_usage(output: str, fallback=None) -> dict:
    """v1.4.14 按标签检索：一次扫描 labels/*.txt，聚合「每个类别被哪些图片使用」。

    只读取每行第一个 token（类别 ID），按 classes.txt 映射为类别名。返回：
      usage       {类别名: 图片数}
      names_by_cls {类别名: [图片 stem, ...]}   # 不含扩展名，与 images/labeled 文件名 stem 一致
      classes     类别表（含占位过滤前的完整表，前端自行跳过 __unused_）
    空 txt（负样本）不产生任何类别。文件不存在 / 类别 ID 越界的行忽略。
    """
    classes = load_classes(output, fallback)
    usage: dict[str, int] = {}
    by_cls: dict[str, list[str]] = {}
    try:
        with os.scandir(safe_label_dir(output)) as it:
            for e in it:
                if not e.is_file() or not e.name.lower().endswith(".txt"):
                    continue
                if e.name.lower() == CLASS_FILE.lower():
                    continue
                try:
                    with open(e.path, "r", encoding="utf-8",
                              errors="ignore") as fh:
                        lines = fh.read().splitlines()
                except Exception:
                    continue
                seen: set[int] = set()      # 同一张图同一类别只计一次
                for ln in lines:
                    parts = ln.split()
                    if not parts:
                        continue
                    try:
                        cid = int(float(parts[0]))
                    except Exception:
                        continue
                    if cid < 0 or cid >= len(classes):
                        continue
                    seen.add(cid)
                stem = Path(e.name).stem      # img1.txt -> img1，与图片 stem 对齐
                for cid in seen:
                    cname = classes[cid]
                    if not cname or cname.startswith(SLOT_PREFIX):
                        continue
                    usage[cname] = usage.get(cname, 0) + 1
                    by_cls.setdefault(cname, []).append(stem)
    except Exception:
        pass
    for k in by_cls:
        by_cls[k].sort()
    return {"ok": True, "usage": usage, "names_by_cls": by_cls,
            "classes": classes}


def load_infer_classes(output: str, fallback=None) -> list[str]:
    """v1.4.15：读取 infer_label/classes.txt；不存在时退回 fallback（模型类别）。

    与 load_classes（读 labels/classes.txt）分开，避免人工标注类别表影响推理筛选。
    """
    fb = _dedup(fallback)
    try:
        p = safe_infer_dir(output) / CLASS_FILE
    except ValueError:
        return fb or list(DEFAULT_CLASSES)
    if not p.is_file():
        return fb or list(DEFAULT_CLASSES)
    try:
        names = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()]
    except Exception:
        return fb or list(DEFAULT_CLASSES)
    return _dedup(names) or fb or list(DEFAULT_CLASSES)


def infer_label_usage(output: str, fallback=None) -> dict:
    """v1.4.15 按推理结果筛选：一次扫描 infer_label/*.txt，聚合「每个类别被哪些图片检测到」。

    数据源是推理结果（infer_label/*.txt），类别名来自 infer_label/classes.txt
    （行号 = 类别 ID），不是人工标注 labels/。返回结构与 label_usage 一致：
      usage        {类别名: 图片数}
      names_by_cls {类别名: [图片 stem, ...]}   # 与 images/labeled 文件名 stem 对齐
      classes      类别表（含占位过滤前的完整表）
      source       "infer"（供前端识别数据源）
    空 txt（无检测框）不产生任何类别。类别 ID 越界 / 占位行忽略。
    """
    classes = load_infer_classes(output, fallback)
    usage: dict[str, int] = {}
    by_cls: dict[str, list[str]] = {}
    try:
        with os.scandir(safe_infer_dir(output)) as it:
            for e in it:
                if not e.is_file() or not e.name.lower().endswith(".txt"):
                    continue
                if e.name.lower() == CLASS_FILE.lower():
                    continue
                try:
                    with open(e.path, "r", encoding="utf-8",
                              errors="ignore") as fh:
                        lines = fh.read().splitlines()
                except Exception:
                    continue
                seen: set[int] = set()      # 同一张图同一类别只计一次
                for ln in lines:
                    parts = ln.split()
                    if not parts:
                        continue
                    try:
                        cid = int(float(parts[0]))
                    except Exception:
                        continue
                    if cid < 0 or cid >= len(classes):
                        continue
                    seen.add(cid)
                stem = Path(e.name).stem      # img1.txt -> img1，与图片 stem 对齐
                for cid in seen:
                    cname = classes[cid]
                    if not cname or cname.startswith(SLOT_PREFIX):
                        continue
                    usage[cname] = usage.get(cname, 0) + 1
                    by_cls.setdefault(cname, []).append(stem)
    except Exception:
        pass
    for k in by_cls:
        by_cls[k].sort()
    return {"ok": True, "usage": usage, "names_by_cls": by_cls,
            "classes": classes, "source": "infer"}


def save_yolo(output: str, name: str, width, height, boxes,
              classes=None, fallback=None) -> dict:
    """把像素坐标的框写成 YOLO txt（放 labels/），并维护 classes.txt。"""
    name = _image_name(name)
    w_img = max(1, int(round(_num(width, 1))))
    h_img = max(1, int(round(_num(height, 1))))
    cls_list = [str(c).strip() for c in (classes or []) if str(c).strip()]
    if not cls_list:
        cls_list = load_classes(output, fallback)

    norm: list[tuple[int, float, float, float, float]] = []
    for b in (boxes or []):
        if not isinstance(b, dict):
            continue
        label = str(b.get("name") or "object").strip() or "object"
        if label not in cls_list:
            cls_list.append(label)
        cid = cls_list.index(label)

        x1, x2 = sorted((_num(b.get("xmin")), _num(b.get("xmax"))))
        y1, y2 = sorted((_num(b.get("ymin")), _num(b.get("ymax"))))
        x1 = min(max(x1, 0.0), float(w_img))
        x2 = min(max(x2, 0.0), float(w_img))
        y1 = min(max(y1, 0.0), float(h_img))
        y2 = min(max(y2, 0.0), float(h_img))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        norm.append((
            cid,
            ((x1 + x2) / 2) / w_img,
            ((y1 + y2) / 2) / h_img,
            (x2 - x1) / w_img,
            (y2 - y1) / h_img,
        ))

    cls_list = save_classes(output, cls_list)
    p = safe_label(output, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
             for cid, cx, cy, bw, bh in norm]
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return {
        "ok": True, "txt": str(p), "boxes": len(norm),
        "classes": cls_list, "width": w_img, "height": h_img,
    }


# ---------------------------------------------------------------- 数据集导出 / 清理
def dataset_completeness(output: str) -> dict:
    """导出前检查：images/ 里每张图是否都有对应的 labels/<stem>.txt。

    空标签（负样本）也算已标注；只有一张图连 txt 都没有，才算未完成。
    """
    import os
    root = resolve_output(output)
    names: list[str] = []
    try:
        with os.scandir(root / "images") as it:
            names = [e.name for e in it if e.is_file()
                     and not e.name.startswith(".")
                     and Path(e.name).suffix.lower() in IMAGE_EXTS]
    except (FileNotFoundError, NotADirectoryError):
        names = []
    have: set[str] = set()
    try:
        with os.scandir(root / LABEL_DIR) as it:
            have = {e.name for e in it if e.is_file()
                    and e.name.lower().endswith(".txt")
                    and e.name.lower() != CLASS_FILE.lower()}
    except (FileNotFoundError, NotADirectoryError):
        have = set()
    annotated = sum(1 for n in names if (Path(n).stem + ".txt") in have)
    return {"ok": True, "total": len(names), "annotated": annotated,
            "pending": max(0, len(names) - annotated)}


def build_dataset_zip(output: str, dest) -> dict:
    """把 images/（原图，ZIP 仅存储不重复压缩）与 labels/（YOLO 标签，deflate）打成 ZIP。

    写入 dest（str 或 Path，调用方负责临时文件生命周期），返回打包统计。
    """
    import os
    import zipfile
    root = resolve_output(output)
    n_img = n_lbl = 0
    with zipfile.ZipFile(dest, "w", allowZip64=True) as z:
        img_dir = root / "images"
        if img_dir.is_dir():
            for e in sorted(os.scandir(img_dir), key=lambda x: x.name):
                if not e.is_file() or e.name.startswith("."):
                    continue
                if Path(e.name).suffix.lower() not in IMAGE_EXTS:
                    continue
                z.write(e.path, "images/" + e.name,
                        compress_type=zipfile.ZIP_STORED)
                n_img += 1
        lbl_dir = root / LABEL_DIR
        if lbl_dir.is_dir():
            for e in sorted(os.scandir(lbl_dir), key=lambda x: x.name):
                if not e.is_file() or e.name.startswith("."):
                    continue
                z.write(e.path, "labels/" + e.name,
                        compress_type=zipfile.ZIP_DEFLATED)
                n_lbl += 1
    return {"ok": True, "images": n_img, "labels": n_lbl}


def sync_external_deletions(output: str) -> dict:
    """外部直接删文件后的同步：按 images/ 与 labeled/ 双向对齐，孤儿文件移到备份。

    v1.4.10：新增「labeled/ 缺图」处理——手动删了 labeled/<stem>.jpg 后，
    点同步刷新会把 images/<stem>.<ext> 和对应的 labels/<stem>.txt 一起移到
    <output>/_discarded/sync_<时间戳>/，相当于把这张图从数据集里移除。

    完整规则（移动而非永久删除，classes.txt 永不处理）：
      - labeled/ 里没有对应标注图 -> images/<stem>.<ext> + labels/<stem>.txt 一起移走
      - labels/<stem>.txt 但 images/ 里没有原图 -> 孤立标签移走
      - labeled/<stem>.jpg 但 images/ 里没有原图 -> 孤立标注图移走
    """
    import os
    import shutil
    from datetime import datetime

    root = resolve_output(output)
    img_dir = root / "images"
    lbl_dir = root / LABEL_DIR
    lab_dir = root / "labeled"

    img_entries: list[tuple[str, Path]] = []
    img_stems: set[str] = set()
    if img_dir.is_dir():
        for e in os.scandir(img_dir):
            if (e.is_file() and not e.name.startswith(".")
                    and Path(e.name).suffix.lower() in IMAGE_EXTS):
                img_entries.append((Path(e.name).stem, Path(e.path)))
                img_stems.add(Path(e.name).stem)

    lab_stems: set[str] = set()
    if lab_dir.is_dir():
        for e in os.scandir(lab_dir):
            if (e.is_file() and not e.name.startswith(".")
                    and Path(e.name).suffix.lower() in IMAGE_EXTS):
                lab_stems.add(Path(e.name).stem)

    # 1) labeled/ 缺图：images 里的原图 + 对应标签一起移走
    missing_labeled_images: list[Path] = []
    labels_of_missing: list[Path] = []
    for stem, p in img_entries:
        if stem in lab_stems:
            continue
        missing_labeled_images.append(p)
        lp = lbl_dir / (stem + ".txt")
        if lp.is_file():
            labels_of_missing.append(lp)

    # 2) 没有原图的孤儿标签 / 孤儿标注图
    orphan_labels: list[Path] = []
    if lbl_dir.is_dir():
        for e in os.scandir(lbl_dir):
            if (not e.is_file() or e.name.startswith(".")
                    or not e.name.lower().endswith(".txt")
                    or e.name.lower() == CLASS_FILE.lower()):
                continue
            if Path(e.name).stem not in img_stems:
                orphan_labels.append(Path(e.path))

    orphan_labeled: list[Path] = []
    if lab_dir.is_dir():
        for e in os.scandir(lab_dir):
            if (not e.is_file() or e.name.startswith(".")
                    or Path(e.name).suffix.lower() not in IMAGE_EXTS):
                continue
            if Path(e.name).stem not in img_stems:
                orphan_labeled.append(Path(e.path))

    result = {"ok": True, "images": len(img_stems),
              "moved_images": 0, "moved_labels": 0, "moved_labeled": 0,
              "backup": ""}
    if not (missing_labeled_images or orphan_labels or orphan_labeled):
        return result

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = root / "_discarded" / ("sync_" + stamp)
    for sub in ("images", "labels", "labeled"):
        (backup / sub).mkdir(parents=True, exist_ok=True)

    def _move(files: list[Path], sub: str) -> int:
        moved = 0
        for src in files:
            dst = backup / sub / src.name
            if dst.exists():
                i = 1
                while True:
                    cand = backup / sub / (src.stem + "_" + str(i) + src.suffix)
                    if not cand.exists():
                        dst = cand
                        break
                    i += 1
            shutil.move(str(src), str(dst))
            moved += 1
        return moved

    result["moved_images"] = _move(missing_labeled_images, "images")
    moved_labels = _move(labels_of_missing, "labels")
    result["moved_labels"] = moved_labels + _move(orphan_labels, "labels")
    result["moved_labeled"] = _move(orphan_labeled, "labeled")
    result["backup"] = str(backup)
    return result


