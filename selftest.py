# -*- coding: utf-8 -*-
"""核心逻辑自检：不需要图形界面，也不需要真实模型。

自动生成「静止」和「有运动」两段合成视频，跑一遍功能一，再模拟人工删除
部分带标签图片，跑一遍功能二，验证两个文件夹最终一一对应。

运行： python selftest.py
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from video_tool.cleaner import CleanConfig, apply as clean_apply, scan as clean_scan
from video_tool.detector import OnnxDetector
from video_tool.processor import ExtractConfig, run_extract
from video_tool.utils import imread, imwrite, open_video_capture

W, H, N = 320, 240, 60


def make_video(path: Path, moving: bool) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 25.0, (W, H))
    if not writer.isOpened():
        raise RuntimeError("无法创建合成视频，检查 OpenCV 是否带视频编码支持")
    for i in range(N):
        frame = np.full((H, W, 3), 40, dtype=np.uint8)
        cv2.putText(frame, "FIXED BACKGROUND", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        x = 20 + (i * 4) % (W - 80) if moving else 60
        cv2.rectangle(frame, (x, 90), (x + 60, 150), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"  [OK] {msg}")


def test_onnx_decode() -> None:
    print("[1/6] ONNX 后处理解码")
    d = OnnxDetector.__new__(OnnxDetector)  # 不需要真实 session
    pred = np.zeros((1, 6, 4), dtype=np.float32)  # nc=2, N=4
    pred[0, :, 0] = [100, 100, 40, 40, 0.90, 0.10]
    pred[0, :, 1] = [200, 120, 30, 30, 0.10, 0.80]
    dets = d._decode(pred, 0.25, 0.45, 1.0, 0.0, 0.0, W, H)
    check(len(dets) == 2, "标准 detect head ([1,4+nc,N]) 解析出 2 个框")
    check(any(x.cls_id == 0 for x in dets) and any(x.cls_id == 1 for x in dets),
          "类别 ID 正确")

    e2e = np.zeros((1, 2, 6), dtype=np.float32)
    e2e[0, 0] = [10, 10, 50, 50, 0.9, 3]
    e2e[0, 1] = [60, 60, 90, 90, 0.1, 1]
    dets2 = d._decode(e2e, 0.25, 0.45, 1.0, 0.0, 0.0, W, H)
    check(len(dets2) == 1 and dets2[0].cls_id == 3, "end2end ([1,N,6]) 格式解析正确")

    # nc=2 的标准 head 也是 [N,6]，不能被误判成 end2end
    head2 = np.zeros((1, 3, 6), dtype=np.float32)
    head2[0, 0] = [100, 100, 40, 40, 0.90, 0.10]
    head2[0, 1] = [200, 120, 30, 30, 0.20, 0.85]
    head2[0, 2] = [50, 50, 20, 20, 0.10, 0.05]
    dets3 = d._decode(head2, 0.25, 0.45, 1.0, 0.0, 0.0, W, H)
    check(len(dets3) == 2 and any(x.cls_id == 1 for x in dets3),
          "nc=2 的 [1,N,6] 标准 head 未被误判为 end2end")


def test_unicode_io(tmp: Path) -> None:
    print("[2/6] 中文路径读写")
    cn = tmp / "中文 目录" / "测试 图片.jpg"
    img = np.full((20, 20, 3), (10, 120, 240), dtype=np.uint8)
    check(imwrite(cn, img), "中文路径写图片")
    got = imread(cn)
    check(got is not None and got.shape == img.shape, "中文路径读图片")


def test_extract(tmp: Path):
    print("[3/6] 功能一：静止检测 + 抽帧")
    inp = tmp / "videos"
    out = tmp / "output"
    inp.mkdir(parents=True, exist_ok=True)
    make_video(inp / "a_static.mp4", moving=False)
    make_video(inp / "b_moving.mp4", moving=True)

    # 中文路径打开视频（OpenCV 在 Windows 上的常见坑）
    cn_dir = tmp / "中文 视频目录"
    cn_dir.mkdir(parents=True, exist_ok=True)
    cn_video = cn_dir / "静止 片段.mp4"
    shutil.copy(inp / "a_static.mp4", cn_video)
    cap = open_video_capture(cn_video)
    check(cap is not None and cap.isOpened(), "中文路径可打开视频")
    if cap is not None:
        ok, frame = cap.read()
        check(ok and frame is not None, "中文路径视频可读取帧")
        cap.release()

    cfg = ExtractConfig(
        input_dir=str(inp), output_dir=str(out), model_path="",
        frame_mode="fps", frame_value=5.0,
        static_check=True, static_threshold=3.0,
        static_change_ratio=0.10, static_samples=8,
        image_ext=".jpg", jpeg_quality=90,
    )
    stats = run_extract(cfg, log=lambda m: print("    " + m),
                        progress=lambda r, m: None)
    print("    " + stats.summary)
    check(stats.videos_total == 2, "识别到 2 个视频")
    check(stats.videos_static_skipped == 1, "静止视频被跳过 1 个")
    check(stats.videos_processed == 1, "有运动的视频被处理 1 个")
    check(stats.videos_failed == 0, "没有处理失败的视频")
    check(stats.frames_saved > 0, f"成功导出 {stats.frames_saved} 张图片")

    images = sorted((out / "images").glob("*.jpg"))
    labeled = sorted((out / "labeled").glob("*.jpg"))
    check(len(images) == len(labeled) == stats.frames_saved,
          "images/ 与 labeled/ 数量一致")
    check([f.name for f in images] == [f.name for f in labeled],
          "images/ 与 labeled/ 文件名一一对应")
    check(all(f.name.startswith("b_moving_") for f in images),
          "只导出了第 2 个（非静止）视频，且文件名不带 v002_ 序号")
    return out


def test_clean(out: Path) -> None:
    print("[4/6] 功能二：同步清理原图")
    labeled_dir, images_dir = out / "labeled", out / "images"
    labeled = sorted(labeled_dir.glob("*.jpg"))
    removed = labeled[::2]
    for f in removed:
        f.unlink()
    keep_expect = len(labeled) - len(removed)

    cfg = CleanConfig(labeled_dir=str(labeled_dir), images_dir=str(images_dir),
                      mode="trash")
    plan = clean_scan(cfg)
    print("    " + plan.summary)
    check(len(plan.to_remove) == len(removed), "扫描出的待移除原图数量正确")
    check(len(plan.kept) == keep_expect, "保留数量正确")

    stats = clean_apply(plan, cfg, log=lambda m: print("    " + m))
    check(stats["removed"] == len(removed) and stats["failed"] == 0, "清理全部成功")
    check(bool(stats["backup"]) and Path(stats["backup"]).is_dir(), "备份目录已创建")
    check(len(list(Path(stats["backup"]).glob("*.jpg"))) == len(removed),
          "被移除的原图都在备份目录里（未彻底删除）")
    check(len(list(images_dir.glob("*.jpg"))) == keep_expect, "原图文件夹剩余数量正确")
    check(sorted(f.stem for f in images_dir.glob("*.jpg")) ==
          sorted(f.stem for f in labeled_dir.glob("*.jpg")),
          "清理后两个文件夹严格一一对应")


def test_webui(tmp: Path) -> None:
    print("[5/6] 网页界面 HTTP API")
    import json
    import threading
    import time
    import urllib.parse
    import urllib.request
    from http.server import ThreadingHTTPServer
    from video_tool import webui

    srv = ThreadingHTTPServer(("127.0.0.1", 0), webui.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def get(path):
        with urllib.request.urlopen(base + path, timeout=5) as r:
            return r.read()

    def post(path, data):
        req = urllib.request.Request(
            base + path, data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    def wait_done(timeout=60):
        t0 = time.time()
        while time.time() - t0 < timeout:
            s = json.loads(get("/api/state?since=0"))
            if not s["busy"]:
                return s
            time.sleep(0.2)
        raise AssertionError("网页任务超时未完成")

    try:
        check(json.loads(get("/api/health"))["ok"], "/api/health 正常")
        html = get("/").decode("utf-8")
        check("视频数据处理工具" in html and "/api/extract" in html, "首页 HTML 完整")
        dirs = json.loads(get("/api/dirs?path=" + urllib.parse.quote(str(tmp))))
        check("dirs" in dirs, "/api/dirs 返回目录列表")

        vdir = tmp / "web_videos"
        vdir.mkdir(exist_ok=True)
        make_video(vdir / "clip.mp4", True)
        out = tmp / "web_out"
        # 人工标注放在 labels/，抽帧不得删除（避免覆盖人工成果）
        (out / "labels").mkdir(parents=True, exist_ok=True)
        (out / "labels" / "old.txt").write_text("legacy", encoding="utf-8")
        r = post("/api/extract", {
            "input": str(vdir), "output": str(out), "model": "",
            "frame_value": 5, "static_check": False,   # 故意传 false，后端应强制启用
        })
        check(r.get("ok"), "POST /api/extract 启动成功")
        s = wait_done()
        check(s["stats"]["frames_saved"] > 0,
              f"网页任务导出 {s['stats']['frames_saved']} 张图片")
        check(s["total"] > 0 and len(s["logs"]) > 0, "日志可通过 API 轮询获取")
        check(any("静止检测" in x for x in s["logs"]),
              "静止检测强制默认启用（忽略前端传 false）")
        check(any("采样 8 帧" in x for x in s["logs"]),
              "静止检测使用 8 帧快速默认参数")
        check("原视频分辨率" in "\n".join(s["logs"]), "日志标明保持原视频分辨率")
        check((out / "labels" / "old.txt").is_file(),
              "抽帧不删除已有 labels/（人工标注受保护）")
        check(any("自动标注" in x and "labels" in x for x in s["logs"]),
              "日志说明自动标注不写 labels")

        # CORS 预检：页面从其它本地端口打开时也能自动连上服务
        req = urllib.request.Request(base + "/api/state", method="OPTIONS")
        with urllib.request.urlopen(req, timeout=5) as resp:
            check(resp.status == 204 and
                  resp.headers.get("Access-Control-Allow-Origin") == "*",
                  "CORS 预检通过（支持跨端口自动连接）")

        labeled = sorted((out / "labeled").glob("*.jpg"))
        removed = labeled[:3]
        for f in removed:
            f.unlink()
        r2 = post("/api/clean-scan", {"output": str(out)})
        check(r2["ok"] and r2["plan"]["removed"] == 3 and r2["plan"]["total"] >= 3,
              "POST /api/clean-scan 按输出文件夹自动推导路径且预览正确（精简统计）")
        check(r2["plan"]["kept"] == r2["plan"]["total"] - 3,
              "清理统计：原有 / 保留 / 删除 张数一致")
        r3 = post("/api/clean-apply", {"output": str(out)})
        check(r3["ok"], "POST /api/clean-apply 启动成功")
        s2 = wait_done()
        check("清理完成" in s2["status"], "清理任务完成")
        check(not (out / "_discarded").exists(), "彻底删除模式不生成备份目录")
        check(all(not (out / "images" / f.name).exists() for f in removed),
              "对应原图被永久删除（不可恢复）")
        check(sorted(f.stem for f in (out / "images").glob("*.jpg")) ==
              sorted(f.stem for f in (out / "labeled").glob("*.jpg")),
              "网页界面清理后两文件夹一一对应")
    finally:
        srv.shutdown()
        srv.server_close()


def test_review_annotate(tmp: Path) -> None:
    print("[6/6] 人工复核单张预览 + 在线标注（YOLO / labels 目录）")
    import json
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.error import HTTPError
    from urllib.parse import urlencode
    from urllib.request import Request, urlopen

    from video_tool import annotator, webui

    srv = ThreadingHTTPServer(("127.0.0.1", 0), webui.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def get(path):
        try:
            with urlopen(base + path, timeout=8) as r:
                return r.read()
        except HTTPError as e:          # 400 也能读到 JSON 错误体
            return e.read()

    def post(path, data):
        req = Request(base + path, data=json.dumps(data).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(req, timeout=8) as r:
                return json.loads(r.read())
        except HTTPError as e:
            return json.loads(e.read())

    def query(path, **kw):
        return path + "?" + urlencode(kw)

    try:
        # ---- 准备输出目录（直接跑功能一，速度快且不依赖 HTTP 任务状态）----
        vdir = tmp / "rv_videos"
        vdir.mkdir(exist_ok=True)
        make_video(vdir / "clip.mp4", True)
        out = tmp / "rv_out"
        out.mkdir(exist_ok=True)
        run_extract(ExtractConfig(
            input_dir=str(vdir), output_dir=str(out), model_path="",
            frame_mode="fps", frame_value=5.0, static_check=True,
            static_threshold=2.0, static_samples=8, image_ext=".jpg",
        ), log=lambda m: None)
        imgs = sorted((out / "images").glob("*.jpg"))
        check(len(imgs) >= 2, f"准备 {len(imgs)} 张待复核图片")

        # ---- 1. 静止检测强制默认 + 前端形态 ----
        check(webui._extract_cfg({"static_check": False}).static_check is True,
              "后端强制 static_check=True（忽略前端传值）")
        html = get("/").decode("utf-8")
        check("static_check" not in html and "静止检测" not in html,
              "前端完全不显示静止检测（默认内置、无需设置）")
        check("anno_filelist" in html and "anno_class_groups" in html and
              "标注进度" in html and "elapsed-badge" in html,
              "前端含图片列表 / 类别分组 / 标注进度 / 耗时徽章")
        check("单张大图" in html and "标记删除" in html and "review-index" in html,
              "前端为单张大图复核（翻页 / 快捷删除）")
        check("Pascal VOC" not in html and "labels/" in html,
              "前端只提 YOLO 标签，标签目录为 labels/")

        # ---- 2. 图片索引 / 大图接口 ----
        idx = json.loads(get(query("/api/review-index", output=str(out), view="labeled")))
        check(idx["ok"] and idx["total"] == len(imgs) and len(idx["names"]) == len(imgs),
              f"/api/review-index 列出 {idx['total']} 张图片")
        check(idx["annotated"] == [], "初始没有已标注图片")
        raw = get(query("/api/file", output=str(out), kind="labeled", name=idx["names"][0]))
        check(raw[:2] == b"\xff\xd8", "大图接口返回原始 JPEG 字节（不缩略）")
        bad = json.loads(get(query("/api/file", output=str(out), kind="images",
                                   name="../evil.jpg")))
        check(not bad.get("ok"), "目录穿越 / 非法文件名被拒绝")
        imgidx = json.loads(get(query("/api/review-index", output=str(out), view="images")))
        check(imgidx["view"] == "images" and imgidx["total"] == len(imgs), "可切换为原图视图")

        # ---- 3. 类别表（放 labels/，与 labelImg 一致）----
        c = post("/api/classes", {"output": str(out), "classes": ["person", "缺陷"]})
        check(c["ok"] and c["classes"] == ["person", "缺陷"], "类别表写入成功")
        check((out / "labels" / "classes.txt").is_file(), "classes.txt 位于 labels/")
        c2 = json.loads(get(query("/api/classes", output=str(out))))
        check(c2["classes"] == ["person", "缺陷"], "类别表可读回（含中文类别）")

        # ---- 4. 在线标注：只写 YOLO txt ----
        name = idx["names"][0]
        stem = Path(name).stem
        boxes = [
            {"name": "person", "xmin": 10, "ymin": 20, "xmax": 110, "ymax": 120},
            {"name": "缺陷", "xmin": 200, "ymin": 30, "xmax": 280, "ymax": 100},
        ]
        sv = post("/api/annotation", {"output": str(out), "name": name,
                                      "width": 320, "height": 240,
                                      "boxes": boxes, "classes": ["person", "缺陷"]})
        check(sv["ok"] and sv["boxes"] == 2, "保存 2 个标注框")
        txt = out / "labels" / (stem + ".txt")
        check(txt.is_file(), "标签写入 labels/<图片名>.txt")
        check(not (out / "images" / (stem + ".xml")).exists() and
              not (out / "images" / (stem + ".txt")).exists(),
              "不再生成 VOC xml / images 内的 txt")
        lines = txt.read_text(encoding="utf-8").splitlines()
        check(len(lines) == 2, "txt 共 2 行 = 2 个框")
        p0 = lines[0].split()
        check(len(p0) == 5 and p0[0] == "0", "YOLO 格式：cls cx cy w h，ID 按 classes.txt")
        cx, cy, bw, bh = (float(x) for x in p0[1:])
        check(abs(cx - 60 / 320) < 1e-4 and abs(cy - 70 / 240) < 1e-4 and
              abs(bw - 100 / 320) < 1e-4 and abs(bh - 100 / 240) < 1e-4,
              "归一化中心点与宽高计算正确")
        check(lines[1].split()[0] == "1", "第二个框类别 ID 为 1（缺陷）")
        a = json.loads(get(query("/api/annotation", output=str(out), name=name)))
        check(a["exists"] and len(a["boxes"]) == 2 and
              abs(a["boxes"][0]["cx"] - 60 / 320) < 1e-4, "已有 YOLO 标签可回显")
        idx2 = json.loads(get(query("/api/review-index", output=str(out), view="labeled")))
        check(stem in idx2["annotated"], "索引里标记为已标注")

        # ---- 4b. 自动保存：连发多次也不刷屏日志 ----
        before = len(webui.STATE.logs)
        autos = [post("/api/annotation", {"output": str(out), "name": name,
                                          "width": 320, "height": 240,
                                          "boxes": boxes, "classes": ["person", "缺陷"],
                                          "auto": True}) for _ in range(3)]
        grew = len(webui.STATE.logs) - before
        check(all(x.get("ok") for x in autos) and grew <= 1,
              "自动保存响应正常，日志按 5 秒节流（3 次最多新增 1 条）")

        # ---- 5. 越界坐标裁剪到 0~1 ----
        sv2 = annotator.save_yolo(str(out), imgs[1].name, 320, 240,
                                  [{"name": "person", "xmin": -50, "ymin": -10,
                                    "xmax": 999, "ymax": 999}])
        check(sv2["ok"] and sv2["boxes"] == 1, "越界框被规范化保存")
        ln2 = (out / "labels" / (imgs[1].stem + ".txt")).read_text(
            encoding="utf-8").splitlines()[0].split()
        _, cx2, cy2, bw2, bh2 = ln2[0], float(ln2[1]), float(ln2[2]), float(ln2[3]), float(ln2[4])
        check(abs(cx2 - 0.5) < 1e-4 and abs(cy2 - 0.5) < 1e-4 and
              abs(bw2 - 1.0) < 1e-4 and abs(bh2 - 1.0) < 1e-4,
              "坐标被裁剪到原图范围内（归一化 0~1）")

        # ---- 6. 在线删除：两个文件夹 + labels 同步 ----
        rd = post("/api/review-delete", {"output": str(out), "names": [name]})
        check(rd["ok"] and rd["removed"]["images"] == 1 and
              rd["removed"]["labeled"] == 1, "在线删除同步移除 labeled/ 与 images/ 同名图片")
        check(rd["removed"]["yolo"] == 1 and not txt.exists(),
              "同时删除 labels/ 里对应的 YOLO 标签")
        check(not (out / "images" / name).exists() and
              not (out / "labeled" / name).exists(), "同名图片已彻底删除")
        check(sorted(f.stem for f in (out / "images").glob("*.jpg")) ==
              sorted(f.stem for f in (out / "labeled").glob("*.jpg")),
              "删除后两文件夹仍一一对应")
        rd2 = post("/api/review-delete", {"output": str(out), "names": ["../evil.jpg"]})
        check(rd2["ok"] and rd2["removed"]["failed"] == 1, "非法图片名被拒绝删除")

        # ---- 7. v1.2 新增：类别分组 / 标注统计 / 取消负样本 ----
        g0 = json.loads(get(query("/api/classes", output=str(out))))
        check("base_classes" in g0 and "custom_classes" in g0,
              "GET /api/classes 返回模型内置 / 自建分组")
        ca = post("/api/classes-custom",
                  {"output": str(out), "action": "add", "name": "划痕"})
        check(ca.get("ok") and ca["custom_classes"] and
              ca["custom_classes"][-1]["name"] == "划痕",
              "新增自建类别成功（追加末尾，已存标签 ID 不变）")
        ci = ca["custom_classes"][-1]["index"]
        cr = post("/api/classes-custom", {"output": str(out), "action": "rename",
                                          "index": ci, "name": "裂纹"})
        check(cr.get("ok") and cr["classes"][ci] == "裂纹", "自建类别可重命名")
        cd = post("/api/classes-custom", {"output": str(out), "action": "delete",
                                          "index": ci})
        check(cd.get("ok") and str(cd["classes"][ci]).startswith("__unused_") and
              not any(c["index"] == ci for c in cd["custom_classes"]),
              "自建类别可删除：占位保持 ID 稳定，标签不错位")
        cb = post("/api/classes-custom", {"output": str(out), "action": "delete",
                                          "index": 0})
        check(not cb.get("ok"), "模型内置类别不可删除（被拒绝）")
        stt = json.loads(get(query("/api/anno-stats", output=str(out))))
        check(stt["ok"] and stt["total"] >= 1 and "negative" in stt and
              "progress" in stt, "GET /api/anno-stats 返回标注进度 / 负样本统计")
        ng = post("/api/negative", {"output": str(out), "names": [imgs[1].name]})
        check(ng.get("ok") and ng["negative"] >= 1, "标记负样本（空标签）成功")
        cl = post("/api/negative-clear", {"output": str(out)})
        check(cl.get("ok") and cl["cleared"] >= 1, "取消全部负样本：空标签被清除")
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="vdt_selftest_"))
    print("临时目录：", tmp)
    try:
        test_onnx_decode()
        test_unicode_io(tmp)
        out = test_extract(tmp)
        test_clean(out)
        test_webui(tmp)
        test_review_annotate(tmp)
        print("\nSELFTEST PASSED - 所有核心逻辑验证通过")
        return 0
    except Exception as e:
        print("\nSELFTEST FAILED:", e)
        import traceback
        traceback.print_exc()
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
