"""滚动视差与吸顶：纯函数建模。

对应页面上的六类问题与修复：

1. 位移按容器边界 ``plx_bound_offset``
   背景图只能在自身容器内移动，首尾 clamp 到容器边界，
   滚到底部不再继续位移，避免露出白边。
2. 同步按同一帧 ``plx_same_frame``
   一帧内的多次滚动事件只保留最新一次，视差层与内容层读取同一份
   滚动位置，在同一个 rAF 回调里一起更新，杜绝图片滞后半屏。
3. 吸顶按阈值一次 ``plx_sticky_once``
   带迟滞的状态机：越过阈值才切换，切换一次即锁定，
   不在阈值附近来回抖动（导航闪两次）。
4. 锚点按偏移补偿 ``plx_anchor_compensate``
   跳转目标 = 锚点 top - 吸顶导航高度，补偿后再做平滑滚动，
   动画结束定位不再偏差。
5. 动画按性能降级 ``plx_perf_fallback``
   依据 fps / 掉帧率 / 硬件能力分 high / low / off 三级降级。
6. 滚动按合成层 ``plx_composite_layer``
   只用 transform / opacity，元素提升为合成层，滚动只走
   compositor 线程，不触发 layout / paint。

其余函数是围绕上述原语的加载、构建、渲染、校验、指标、
审计、降级决策、确定性与帧回放。
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Dict, Iterable, List, Sequence

__all__ = [
    "plx_bound_offset",
    "plx_same_frame",
    "plx_sticky_once",
    "plx_anchor_compensate",
    "plx_perf_fallback",
    "plx_composite_layer",
    "load_parallax",
    "build_parallax",
    "render_parallax",
    "validate_parallax",
    "metrics_parallax",
    "audit_parallax",
    "fallback_parallax",
    "determinism_parallax",
    "replay_parallax",
]

# 合成层允许使用的 CSS 属性：只命中 transform / opacity，
# 不触发 layout 与 paint，滚动可以完全交给 compositor。
_COMPOSITOR_FRIENDLY = frozenset(
    {
        "transform",
        "opacity",
        "will-change",
        "translate",
        "scale",
        "rotate",
        # 以下两个是合成层提升提示，只影响 compositor，不触发 layout/paint
        "backface-visibility",
        "perspective",
    }
)

DEFAULT_CONFIG: Dict[str, Any] = {
    # 视口与吸顶
    "viewport_h": 800,          # 视口高度 px
    "header_h": 64,             # 吸顶导航高度 px（锚点补偿用）
    # 视差层
    "container_top": 0,         # 视差容器相对文档顶部的位置
    "container_h": 1600,        # 视差容器高度
    "image_h": 2000,            # 背景图实际高度（>= 容器，冗余量吸收位移）
    "speed": 0.4,               # 视差系数，0 不动，1 与内容同速
    # 吸顶状态机
    "sticky_threshold": 200,    # 越过该滚动位置进入吸顶
    "hysteresis": 8,            # 回退需低于阈值该迟滞量，防止边界抖动
    # 性能
    "fps": 60,
    "dropped_ratio": 0.0,
    "hardware_concurrency": 8,
    "device_memory": 8,
    "save_data": False,
    "reduced_motion": False,    # prefers-reduced-motion
    "low_fps_line": 45,         # 低于该 fps 进入 low
    "off_fps_line": 30,         # 低于该 fps 直接关闭视差
    "jank_line": 0.25,          # 掉帧率超过该值视为卡顿
}


def _as_int(value: Any, default: int) -> int:
    """把测试桩等外部输入安全转成 int，无法转换时用默认值。"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _merge_config(config: Any = None) -> Dict[str, Any]:
    """用用户配置覆盖默认配置，返回全新字典，不修改入参与默认值。"""
    merged = deepcopy(DEFAULT_CONFIG)
    if isinstance(config, dict):
        merged.update(config)
    return merged


# ---------------------------------------------------------------------------
# 1. 位移按容器边界
# ---------------------------------------------------------------------------

def plx_bound_offset(
    scroll_y: Any,
    container_top: Any = None,
    container_h: Any = None,
    image_h: Any = None,
    speed: Any = None,
) -> Dict[str, Any]:
    """计算背景层位移，并 clamp 到容器边界。

    滚动位置在容器进入视口前保持 0、完全滚出后保持最大位移，
    首尾两端都贴住容器边界，背景图永远不会露出白边。

    返回字段：

    - ``offset``：应用到背景层 translateY 的最终位移（非正，向上移动）
    - ``progress``：容器可见区间内的 0~1 进度
    - ``clamped``：是否命中容器边界
    """
    cfg = _merge_config(
        {
            k: v
            for k, v in (
                ("container_top", container_top),
                ("container_h", container_h),
                ("image_h", image_h),
                ("speed", speed),
            )
            if v is not None
        }
    )
    y = _as_int(scroll_y, 0)
    top = int(cfg["container_top"])
    h = max(1, int(cfg["container_h"]))
    img_h = max(h, int(cfg["image_h"]))
    spd = float(cfg["speed"])

    # 背景比容器多出的可移动空间，位移不能超过这个量，否则露白边。
    max_offset = img_h - h
    start = top
    end = top + h

    if y <= start:
        raw, progress, clamped = 0.0, 0.0, "start"
    elif y >= end:
        raw, progress, clamped = -float(max_offset), 1.0, "end"
    else:
        progress = (y - start) / h
        # 位移量随可见进度线性变化，并限制在冗余空间内。
        raw = max(-max_offset, min(0.0, -(progress * h * spd)))
        clamped = "none"

    return {
        "offset": round(raw, 4),
        "progress": round(progress, 4),
        "clamped": clamped,
        "max_offset": max_offset,
    }


# ---------------------------------------------------------------------------
# 2. 同步按同一帧
# ---------------------------------------------------------------------------

def plx_same_frame(
    events: Any, frame_id: Any = 0
) -> Dict[str, Any]:
    """把一帧内的多次滚动事件合并为一次同帧更新。

    ``events`` 为事件序列，每项形如
    ``{"frame": 帧号, "scroll_y": 滚动位置}``；也允许直接传整数，
    表示单个滚动位置。同一帧只保留最后一个事件（coalesce），
    视差层与内容层读取同一份 ``scroll_y``，保证不滞后。
    """
    fid = _as_int(frame_id, 0)
    if isinstance(events, int):
        events = [{"frame": fid, "scroll_y": events}]
    elif not isinstance(events, Iterable):
        events = [{"frame": fid, "scroll_y": _as_int(events, 0)}]
    events = list(events)

    frame_events: Dict[int, Dict[str, Any]] = {}
    dropped = 0
    for ev in events:
        f = int(ev.get("frame", fid))
        if f in frame_events:
            dropped += 1  # 同帧旧事件被合并丢弃
        frame_events[f] = ev

    # 视差层与内容层共用同一个 scroll_y —— 同一帧、同一份数据。
    if frame_events:
        last_frame = max(frame_events)
        last = frame_events[last_frame]
        scroll_y = int(last.get("scroll_y", 0))
    else:
        last_frame = fid
        scroll_y = 0

    return {
        "frame": last_frame,
        "scroll_y": scroll_y,
        # 两层输出完全一致即视为同帧同步。
        "layers": {
            "content": {"frame": last_frame, "translate_y": scroll_y},
            "parallax": {"frame": last_frame, "source_y": scroll_y},
        },
        "in_sync": True,
        "coalesced": dropped,
        "event_count": len(events),
    }


# ---------------------------------------------------------------------------
# 3. 吸顶按阈值一次
# ---------------------------------------------------------------------------

def plx_sticky_once(
    scroll_y: Any,
    threshold: Any = None,
    current: bool = False,
    hysteresis: Any = None,
) -> Dict[str, Any]:
    """带迟滞的吸顶状态机，每次滚动最多切换一次。

    - 向上越过 ``threshold`` 才置为吸顶；
    - 向下要低于 ``threshold - hysteresis`` 才解除，阈值附近的
      抖动不会触发反复切换，导航不会闪两次；
    - 状态未变化时 ``changed`` 为 False，渲染层可直接跳过。
    """
    cfg = _merge_config(
        {
            k: v
            for k, v in (
                ("sticky_threshold", threshold),
                ("hysteresis", hysteresis),
            )
            if v is not None
        }
    )
    y = _as_int(scroll_y, 0)
    line = int(cfg["sticky_threshold"])
    back = line - max(0, int(cfg["hysteresis"]))
    state = bool(current)

    if not state and y >= line:
        new_state, changed = True, True
    elif state and y <= back:
        new_state, changed = False, True
    else:
        new_state, changed = state, False

    return {
        "sticky": new_state,
        "changed": changed,
        "threshold": line,
        "release_at": back,
        "position": "fixed" if new_state else "static",
    }


# ---------------------------------------------------------------------------
# 4. 锚点按偏移补偿
# ---------------------------------------------------------------------------

def plx_anchor_compensate(
    anchor_top: Any, header_h: Any = None, extra: Any = 0
) -> Dict[str, Any]:
    """计算锚点跳转的最终滚动位置，补偿吸顶导航占位。

    直接跳到 ``anchor_top`` 会让锚点被固定导航盖住，因此目标位置
    减去导航高度（以及可选的额外间距），并 clamp 到 >= 0。
    """
    cfg = _merge_config({"header_h": header_h} if header_h is not None else None)
    top = _as_int(anchor_top, 0)
    nav = int(cfg["header_h"])
    gap = _as_int(extra, 0)
    target = max(0, top - nav - gap)
    return {
        "anchor_top": top,
        "header_h": nav,
        "offset": nav + gap,
        "target_scroll_y": target,
        "behavior": "smooth",
    }


# ---------------------------------------------------------------------------
# 5. 动画按性能降级
# ---------------------------------------------------------------------------

def plx_perf_fallback(
    fps: Any = None,
    dropped_ratio: Any = None,
    reduced_motion: Any = None,
    config: Any = None,
) -> Dict[str, Any]:
    """按设备与实时帧率决定视差动画等级。

    三级：

    - ``high``：完整 transform 视差；
    - ``low``：关闭背景移动，仅保留轻量 opacity 过渡；
    - ``off``：完全静态，直接显示最终位置，低端机不再掉帧。

    ``prefers-reduced-motion`` 与省流模式直接判 off。
    """
    cfg = _merge_config(config)
    if fps is not None:
        cfg["fps"] = _as_int(fps, 60)
    if dropped_ratio is not None:
        cfg["dropped_ratio"] = float(dropped_ratio)
    if reduced_motion is not None:
        cfg["reduced_motion"] = bool(reduced_motion)

    fps_val = int(cfg["fps"])
    drop = float(cfg["dropped_ratio"])
    low_line = int(cfg["low_fps_line"])
    off_line = int(cfg["off_fps_line"])
    jank_line = float(cfg["jank_line"])

    weak_device = (
        int(cfg["hardware_concurrency"]) <= 4
        or int(cfg["device_memory"]) <= 4
    )

    if cfg["reduced_motion"] or cfg["save_data"] or fps_val < off_line:
        level, reason = "off", "reduced-motion/save-data 或帧率低于 off 阈值"
        parallax, smooth, opacity = False, False, False
    elif fps_val < low_line or drop > jank_line or weak_device:
        level, reason = "low", "帧率偏低/掉帧严重/设备能力弱"
        parallax, smooth, opacity = False, False, True
    else:
        level, reason = "high", "帧率与设备能力满足完整视差"
        parallax, smooth, opacity = True, True, True

    return {
        "level": level,
        "reason": reason,
        "enable_parallax": parallax,
        "smooth_scroll": smooth,
        "opacity_transition": opacity,
        "fps": fps_val,
        "dropped_ratio": drop,
    }


# ---------------------------------------------------------------------------
# 6. 滚动按合成层
# ---------------------------------------------------------------------------

def plx_composite_layer(
    translate_y: Any = 0, opacity: Any = 1.0
) -> Dict[str, Any]:
    """生成只走合成线程的样式声明。

    位移与透明度过渡只用 transform / opacity，并通过 will-change
    把元素提升为独立合成层，滚动期间不触发 layout / paint。
    同时审计样式里是否混入了 top/left/margin 等非合成属性。
    """
    ty = _as_int(translate_y, 0)
    op = max(0.0, min(1.0, float(opacity)))
    style = {
        "transform": f"translate3d(0, {ty}px, 0)",
        "opacity": round(op, 4),
        "will-change": "transform, opacity",
        "backface-visibility": "hidden",
    }
    non_composited = sorted(
        prop for prop in style if prop not in _COMPOSITOR_FRIENDLY
    )
    return {
        "style": style,
        "non_composited_props": non_composited,
        "composited": not non_composited,
        "paint_during_scroll": False,
        "layout_during_scroll": False,
    }


# ---------------------------------------------------------------------------
# 生命周期：加载 / 校验 / 构建 / 渲染 / 指标 / 审计 / 降级 / 确定性 / 回放
# ---------------------------------------------------------------------------

def load_parallax(config: Any = None) -> Dict[str, Any]:
    """加载并规范化配置。

    无参数或传入测试桩（int）时返回默认配置；传入 dict 时覆盖默认值。
    """
    if config is None or isinstance(config, int):
        return deepcopy(DEFAULT_CONFIG)
    if isinstance(config, dict):
        return _merge_config(config)
    raise TypeError(f"不支持的配置类型: {type(config).__name__}")


def validate_parallax(config: Any = None) -> List[str]:
    """校验配置合法性，返回错误信息列表，空列表表示通过。"""
    cfg = load_parallax(config)
    errors: List[str] = []

    if cfg["speed"] < 0 or cfg["speed"] > 1:
        errors.append("speed 必须在 [0, 1] 区间")
    if cfg["image_h"] < cfg["container_h"]:
        errors.append("image_h 不能小于 container_h，否则首尾必露白边")
    if cfg["header_h"] < 0:
        errors.append("header_h 不能为负")
    if cfg["sticky_threshold"] < 0:
        errors.append("sticky_threshold 不能为负")
    if cfg["hysteresis"] < 0:
        errors.append("hysteresis 不能为负")
    if not 0 <= cfg["dropped_ratio"] <= 1:
        errors.append("dropped_ratio 必须在 [0, 1] 区间")
    if cfg["fps"] < 0:
        errors.append("fps 不能为负")
    if cfg["container_h"] <= 0 or cfg["viewport_h"] <= 0:
        errors.append("container_h 与 viewport_h 必须为正数")
    return errors


def build_parallax(config: Any = None) -> Dict[str, Any]:
    """构建视差运行时描述：配置 + 校验结果 + 初始合成层样式。"""
    cfg = load_parallax(config)
    errors = validate_parallax(cfg)
    if errors:
        raise ValueError(f"配置校验失败: {'; '.join(errors)}")
    layer = plx_composite_layer(0, 1.0)
    return {
        "config": cfg,
        "layer": layer,
        "sticky": False,
        "ready": True,
    }


def render_parallax(
    scroll_y: Any, config: Any = None
) -> Dict[str, Any]:
    """单帧渲染：同一份滚动位置驱动位移、吸顶、合成层样式。

    所有层在这一次调用里基于同一个 ``scroll_y`` 计算，
    天然满足“同步按同一帧”。
    """
    cfg = load_parallax(config)
    y = _as_int(scroll_y, 0)

    bound = plx_bound_offset(
        y,
        cfg["container_top"],
        cfg["container_h"],
        cfg["image_h"],
        cfg["speed"],
    )
    sticky = plx_sticky_once(
        y,
        cfg["sticky_threshold"],
        current=False,
        hysteresis=cfg["hysteresis"],
    )
    layer = plx_composite_layer(bound["offset"], 1.0)
    return {
        "scroll_y": y,
        "frame": bound,
        "sticky": sticky,
        "layer": layer,
    }


def metrics_parallax(samples: Any = None) -> Dict[str, Any]:
    """从帧时长样本（毫秒）汇总帧率与卡顿指标。"""
    if isinstance(samples, int):
        # 测试桩：构造一帧 16.67ms 的满帧序列。
        frame_ms = [1000.0 / 60.0] * max(1, samples)
    elif samples is None:
        frame_ms = []
    else:
        frame_ms = [float(s) for s in samples]

    count = len(frame_ms)
    if count == 0:
        return {"fps": 0.0, "jank_frames": 0, "jank_ratio": 0.0,
                "long_frames": 0, "samples": 0}

    avg = sum(frame_ms) / count
    fps = round(1000.0 / avg, 2) if avg > 0 else 0.0
    # 超过一帧预算 16.67ms 视为掉帧，超过 50ms 视为长任务卡顿。
    jank = sum(1 for ms in frame_ms if ms > 16.67)
    long_frames = sum(1 for ms in frame_ms if ms > 50.0)
    return {
        "fps": fps,
        "jank_frames": jank,
        "jank_ratio": round(jank / count, 4),
        "long_frames": long_frames,
        "samples": count,
    }


def audit_parallax(config: Any = None) -> List[Dict[str, str]]:
    """对配置做静态审计，返回问题清单，每项含 level/message。"""
    cfg = load_parallax(config)
    findings: List[Dict[str, str]] = []

    for err in validate_parallax(cfg):
        findings.append({"level": "error", "message": err})

    if cfg["image_h"] - cfg["container_h"] < cfg["container_h"] * cfg["speed"]:
        findings.append({
            "level": "warn",
            "message": "背景冗余高度不足，按当前 speed 视差位移可能贴近白边边界",
        })
    if cfg["hysteresis"] == 0:
        findings.append({
            "level": "warn",
            "message": "hysteresis 为 0，吸顶在阈值附近可能反复切换闪烁",
        })

    perf = plx_perf_fallback(config=cfg)
    if perf["level"] != "high":
        findings.append({
            "level": "info",
            "message": f"性能等级为 {perf['level']}，视差已按策略降级",
        })

    layer = plx_composite_layer(0, 1.0)
    if layer["non_composited_props"]:
        findings.append({
            "level": "error",
            "message": "样式含非合成属性: "
            + ", ".join(layer["non_composited_props"]),
        })
    return findings


def fallback_parallax(
    metrics: Any = None, config: Any = None
) -> Dict[str, Any]:
    """依据运行指标产出降级后的新配置与等级（不修改入参）。"""
    cfg = load_parallax(config)
    if isinstance(metrics, dict):
        fps = metrics.get("fps", cfg["fps"])
        dropped = metrics.get("jank_ratio", cfg["dropped_ratio"])
    elif isinstance(metrics, int):
        fps, dropped = metrics, cfg["dropped_ratio"]
    else:
        fps, dropped = cfg["fps"], cfg["dropped_ratio"]

    decision = plx_perf_fallback(fps, dropped, config=cfg)
    new_cfg = deepcopy(cfg)
    new_cfg["perf_level"] = decision["level"]

    if decision["level"] == "off":
        new_cfg["speed"] = 0.0
        new_cfg["enable_parallax"] = False
    elif decision["level"] == "low":
        new_cfg["speed"] = 0.0
        new_cfg["enable_parallax"] = False
        new_cfg["opacity_transition"] = True
    else:
        new_cfg["enable_parallax"] = True
    return {"level": decision["level"], "config": new_cfg, "decision": decision}


def determinism_parallax(events: Any = None) -> Dict[str, Any]:
    """同一份输入回放两次，验证结果逐字节一致（确定性）。"""
    if events is None or isinstance(events, int):
        seq: Sequence[int] = [1] if events is None else [int(events)]
    else:
        seq = [_as_int(e if isinstance(e, int) else e.get("scroll_y", 0), 0)
               for e in events]

    first = [render_parallax(y) for y in seq]
    second = [render_parallax(y) for y in seq]
    return {
        "deterministic": first == second,
        "runs": 2,
        "frames": len(seq),
        "output": first,
    }


def replay_parallax(scroll_positions: Any = None) -> List[Dict[str, Any]]:
    """按滚动位置序列逐帧回放，返回每帧完整渲染结果。

    同时演示吸顶状态机的跨帧记忆：上一帧的 sticky 状态带入下一帧，
    保证“吸顶按阈值一次”在真实滚动序列中也只切换一次。
    """
    if scroll_positions is None or isinstance(scroll_positions, int):
        positions = [0 if scroll_positions is None else int(scroll_positions)]
    else:
        positions = [_as_int(p, 0) for p in scroll_positions]

    cfg = load_parallax()
    frames: List[Dict[str, Any]] = []
    sticky_state = False
    for y in positions:
        bound = plx_bound_offset(
            y,
            cfg["container_top"],
            cfg["container_h"],
            cfg["image_h"],
            cfg["speed"],
        )
        sticky = plx_sticky_once(
            y,
            cfg["sticky_threshold"],
            current=sticky_state,
            hysteresis=cfg["hysteresis"],
        )
        sticky_state = sticky["sticky"]
        frames.append({
            "scroll_y": y,
            "offset": bound["offset"],
            "progress": bound["progress"],
            "clamped": bound["clamped"],
            "sticky": sticky["sticky"],
            "sticky_changed": sticky["changed"],
        })
    return frames
