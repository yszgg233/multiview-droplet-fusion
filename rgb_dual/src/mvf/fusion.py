# -*- coding: utf-8 -*-
"""mvf.fusion — 芯片坐标融合跟踪（P5.1/P5.2/P5.4/P5.5 的 v0，路线 A 核心）。

输入：各相机 Observation 流（已含 chip_xy_mm，映射由 perception/标定层完成）
     与 FramePacket 流（时间基准）。输出：TrackState 流 + 摘要。

算法（v0，诚实边界）：
- 锚定拍：以一路相机（默认帧数最多的一路）的帧为时间轴锚点，其余相机
  在 |Δt| ≤ tick_tol_ms 内的帧并入同一拍；配不上的帧如实丢弃并告警。
  TrackState.frame_index = 锚点帧号，与标注/回放的帧号直接对齐。
- 预测：匀速模型，速度由最近两次实测估计（指数平滑）；协方差按过程噪声
  随时间增长。
- 关联：马氏门（track 协方差 + 观测协方差）+ 硬速度门（v_max·dt），
  匈牙利分配（scipy；缺失时退化为贪心并告警）。
- 融合：B2=按代价选一路最优观测；B4=门内多观测逆协方差加权融合
  （实验方案 §2 的 B2/B3/B4 中，等权融合 B3 可用同方差 R 近似触发 B4 路径）。
- 三态：有匹配 → observed；无匹配 → predicted（连续 coast 超限 → unknown，
  转 unknown 记 leave 事件、速度作废）；unknown 轨迹位置与 P 全冻结。
  身份恢复有两条路径并存：门 growing 后的匈牙利门（覆盖小位移，如慢速
  液滴黑障数拍）与 reacquire_dist_mm 半径近邻重关联（覆盖预测已失效的
  情形）。后者半径（4mm）小于全增长门的外沿是**有意设计**：宽门只对
  本就匹配过的轨迹延续，半径重获才允许"换预测基准"，且多候选标记歧义。**能力边界**：黑障期真实位移
  超过重获半径（如 8mm/s × 20 拍 ≈ 10.7mm）时身份不可重获，如实开启
  新轨迹（enter 事件）——纯几何 v0 无外观特征，不假装能跨长黑障重识别。
  全部视角不可见时引擎只可能输出 predicted/unknown——"不伪造实测"由
  结构保证，metrics.state_truthfulness_violations 可独立审计。

TrackState.frame_index 在本模块定义为**融合节拍序号**（全局单调递增），
与 FramePacket 的"相机内帧号"不同；该区分已列入接口草案待澄清项。

未实现（显式 TODO，不假装有）：分裂/合并事件、reassign、外观特征辅助。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mvf.schema import TrackState


class FusionError(ValueError):
    """融合输入不合法。"""


try:
    from scipy.optimize import linear_sum_assignment
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - 环境已装 scipy，此处仅防御
    _HAS_SCIPY = False


@dataclass
class FusionConfig:
    v_max_mm_s: float = 10.0            # EWOD 液滴速度上限（关联硬门）
    gate_sigma: float = 3.5             # 马氏门（单位 σ；3.0 时双路噪声+速度残差会偶发单拍跌落，自愈但伤覆盖率）
    gate_grow_per_coast: float = 0.5    # coast 时门宽逐拍放大系数（MOT gate growing）：
                                        # 机动+单幸存相机下，被门拒的观测会落在门与
                                        # 抑制半径之间被静默吞掉，每次机动白丢数帧
    gate_grow_cap: float = 3.0          # 放大上限（倍）
    q_pos_mm2_per_s: float = 0.01       # 过程噪声（位置方差增长率，慢速液滴）
    max_coast_frames: int = 10          # predicted 连续超过该拍数 → unknown
    prune_after_ticks: int = 30         # unknown 再保持该拍数后从匹配中移除
    spawn_merge_mm: float = 0.5         # 未匹配观测聚类的融合半径（同簇建一条轨迹）
    reacquire_dist_mm: float = 4.0      # unknown 轨迹的身份重获半径（~16 电极格；
                                        # 黑障后预测位置不可信，按固定半径近邻重关联；
                                        # 半径内有多条 unknown 轨迹时标记身份歧义）
    suppress_dist_mm: float = 0.5       # 新轨迹生成抑制半径（标定不一致的量级；
                                        # 与匹配门解耦——边界抖动会把同液滴的
                                        # 第二路观测挤出去，靠距离兜底）
    min_quality: float = 0.1            # 低于该质量的观测不参与定位
    match_mode: str = "b4_fusion"       # "b2_best" | "b4_fusion"
    sigma_v_floor_frac: float = 0.35    # σ_v 下限占 v_max 比例。EWOD 走停/急转
                                        # 剖面下速度可在一拍内大变，σ_v 若随
                                        # n_obs 衰减到底，成熟轨迹门收窄到
                                        # ~0.4mm，停车必断 ID（评审 P0-1）
    default_cov_mm2: list = field(
        default_factory=lambda: [[0.01, 0.0], [0.0, 0.01]])  # 0.1mm² 标定预算
    velocity_alpha: float = 0.3         # 速度估计平滑系数


def _safe_inv(M):
    """带保护的 2x2 求逆：schema 只保证半正定（允许奇异），
    检测退化给出的奇异协方差不得让整个融合崩溃（评审 P0-2）。"""
    M = np.asarray(M, dtype=np.float64)
    try:
        det = float(np.linalg.det(M))
        if abs(det) > 1e-12:
            return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        pass
    return np.linalg.pinv(M)


class _Track:
    __slots__ = ("tid", "x", "y", "vx", "vy", "P", "last_ts", "coast",
                 "status", "last_meas_ts", "region", "n_obs", "prev_meas_xy",
                 "sigma_v")

    def __init__(self, tid, x, y, cov, ts, v_max):
        self.tid = tid
        self.x, self.y = x, y
        self.vx = self.vy = 0.0
        self.P = np.array(cov, dtype=np.float64)
        self.last_ts = ts
        self.coast = 0
        self.status = "observed"
        self.last_meas_ts = ts
        self.region = "unknown"
        self.n_obs = 1
        self.prev_meas_xy = (x, y)   # 最近一次实测位置（速度估计基准）
        # 速度不确定度：新轨迹速度未知 → 取速度上限；实测越多越确信。
        # 马氏门的位置方差下限 (σ_v·dt)² 由它决定——否则速度从 0 起步时
        # 门太紧，轨迹每两拍断一次（首跑实测教训）。
        self.sigma_v = float(v_max)

    def predict_to(self, ts, q_pos_mm2_per_s, grow=True):
        dt = max(0.0, (ts - self.last_ts) / 1e9)
        self.x += self.vx * dt
        self.y += self.vy * dt
        if grow:
            floor = (self.sigma_v * dt) ** 2
            self.P = self.P + np.diag([floor, floor]) \
                + np.eye(2) * q_pos_mm2_per_s * max(dt, 1e-3)
        # grow=False（unknown 轨迹）：位置继续按速度外推（恢复期门要够得着
        # 液滴），但 P 冻结——持续膨胀的 P 会在门竞争中系统性占优（评审 P1-6）
        self.last_ts = ts

    def velocity_from(self, x_new, y_new, ts, alpha):
        """用本次实测与上次实测差分更新速度（调用时 last_meas_ts 尚未更新）。"""
        dt = (ts - self.last_meas_ts) / 1e9
        if dt > 1e-6:
            nvx = (x_new - self.prev_meas_xy[0]) / dt
            nvy = (y_new - self.prev_meas_xy[1]) / dt
            self.vx = alpha * nvx + (1 - alpha) * self.vx
            self.vy = alpha * nvy + (1 - alpha) * self.vy
        self.prev_meas_xy = (x_new, y_new)

    def state_dict(self, *, session_id, tick, ts, event=None, ambiguous=False,
                   sources=None, fused_xy=None, fused_cov=None):
        measured = self.status == "observed"
        return TrackState(
            track_id=self.tid, session_id=session_id, frame_index=tick,
            timestamp_ns=ts, status=self.status,
            position_kind="measured" if measured else
            ("predicted" if self.status == "predicted" else "none"),
            region=self.region,
            chip_xy_mm=([float(fused_xy[0]), float(fused_xy[1])]
                        if measured and fused_xy is not None else
                        [float(self.x), float(self.y)]
                        if self.status == "predicted" else None),
            cov_mm2=([[float(v) for v in row] for row in fused_cov]
                     if measured and fused_cov is not None else
                     [[float(v) for v in row] for row in self.P]
                     if self.status == "predicted" else None),
            source_obs_ids=list(sources or []),
            last_measured_ns=self.last_meas_ts if self.last_meas_ts else None,
            data_age_ms=(ts - self.last_meas_ts) / 1e6
            if self.last_meas_ts else None,
            identity_ambiguous=ambiguous,
            event=event,
        ).to_dict()


@dataclass
class FusionResult:
    states: list                # TrackState dict 流（按节拍顺序）
    tracks: dict                # tid -> summary
    warnings: list
    n_ticks: int
    anchor_camera_id: str = ""


def fuse_observations(session_id, obs_by_cam, pkt_by_cam,
                      cfg: FusionConfig | None = None,
                      anchor_cam=None, tick_tol_ms=50.0):
    """融合多相机观测 → 全局轨迹。

    obs_by_cam: {camera_id: [Observation dict]}（须含 chip_xy_mm / validity /
    quality / frame_index / obs_id / region）
    pkt_by_cam: {camera_id: [FramePacket dict]}（提供 timestamp_ns 时间基准）
    anchor_cam: 锚定相机（默认取帧数最多的一路）；其帧序列即融合节拍。
    """
    cfg = cfg or FusionConfig()
    # 未知 match_mode 早期拒绝，避免静默落到 b4_fusion 分支（FusionError 是 ValueError 子类）
    if cfg.match_mode not in ("b2_best", "b4_fusion"):
        raise FusionError(
            f"未知匹配模式 {cfg.match_mode!r}（仅支持 b2_best / b4_fusion）")
    if not isinstance(obs_by_cam, dict) or not obs_by_cam:
        raise FusionError("obs_by_cam 必须是非空 {camera_id: [Observation]}")
    missing = [c for c in obs_by_cam if c not in pkt_by_cam]
    if missing:
        raise FusionError(f"缺少相机 {missing} 的 FramePacket 时间基准")

    # ---- 每相机：帧按时间排序 + 帧号→观测 ----
    obs_index = {}
    for cam, obs_list in obs_by_cam.items():
        for o in obs_list:
            obs_index.setdefault((cam, o["frame_index"]), []).append(o)
    cam_frames = {}
    for cam in obs_by_cam:
        frs = sorted(pkt_by_cam[cam], key=lambda p: p["timestamp_ns"])
        if not frs:
            raise FusionError(f"相机 {cam} 没有帧记录")
        cam_frames[cam] = frs

    if anchor_cam is None:
        anchor_cam = max(cam_frames, key=lambda c: len(cam_frames[c]))
    if anchor_cam not in cam_frames:
        raise FusionError(f"anchor_cam={anchor_cam!r} 不在输入相机中")
    tol_ns = int(tick_tol_ms * 1e6)

    # 其余相机用指针扫描：给每个锚点找时间最近且在容差内的帧。
    # 帧一旦被某个锚拍消费就推进指针——同一帧不得成为多个拍的证据
    # （评审 P1-5：指针不消费时半速率流会让同一观测重复计数）。
    ptr = {c: 0 for c in cam_frames if c != anchor_cam}
    ticks = []      # (ts, frame_index, {cam: [obs]})
    tolerance_dropped = 0
    for p in cam_frames[anchor_cam]:
        ts_a, fi_a = p["timestamp_ns"], p["frame_index"]
        group = {anchor_cam: obs_index.get((anchor_cam, fi_a), [])}
        for c in ptr:
            lst = cam_frames[c]
            best_jj, best_dt = None, None
            j = ptr[c]
            # 指针只前进；先跳过明显早于窗口的帧
            while j < len(lst) and lst[j]["timestamp_ns"] < ts_a - tol_ns:
                j += 1
            for jj in (j, j + 1):          # 窗口内最多两个候选
                if jj < len(lst):
                    dt = abs(lst[jj]["timestamp_ns"] - ts_a)
                    if dt <= tol_ns and (best_jj is None or dt < best_dt):
                        best_jj, best_dt = jj, dt
            if best_jj is not None:
                ptr[c] = best_jj + 1       # 消费该帧
                group[c] = obs_index.get(
                    (c, lst[best_jj]["frame_index"]), [])
            else:
                group[c] = []
                if j < len(lst):
                    tolerance_dropped += 1  # 还有帧，但都在容差外
        ticks.append((ts_a, fi_a, group))

    tracks: list[_Track] = []
    warnings = []
    if not _HAS_SCIPY:
        warnings.append("scipy 不可用：关联退化为贪心匹配（结果可能次优）")

    states = []
    summary = {}
    next_tid = [1]
    tick_counter = [0]

    def new_track(x, y, cov, ts, region):
        tid = f"G{next_tid[0]:04d}"
        next_tid[0] += 1
        t = _Track(tid, x, y, cov, ts, cfg.v_max_mm_s)
        t.region = region or "unknown"
        tracks.append(t)
        return t

    def gated(track, obs, ts):
        """(d2, ok) 马氏门 + 硬速度门。"""
        z = np.array(obs["chip_xy_mm"], dtype=np.float64)
        diff = z - np.array([track.x, track.y])
        R = np.array(obs.get("cov_mm2") or cfg.default_cov_mm2, dtype=np.float64)
        S = track.P + R
        try:
            sinv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return None, False
        d2 = float(diff @ sinv @ diff)
        # coast 中门逐拍放大（封顶）：刚丢锁的轨迹预测误差偏大，
        # 用固定门会把自己接下来的观测拒之门外，再被生成抑制吞掉
        sigma = cfg.gate_sigma * min(
            1.0 + cfg.gate_grow_per_coast * track.coast, cfg.gate_grow_cap)
        if d2 > sigma ** 2:
            return d2, False
        dist = float(np.hypot(*diff))
        dt = max(1e-3, (ts - track.last_meas_ts) / 1e9) \
            if track.last_meas_ts else 1.0
        if dist > cfg.v_max_mm_s * dt + 2.0:   # 2mm 基础余量（新标定误差）
            return d2, False
        return d2, True

    pruned = 0
    dead_summary = {}
    suppressed_spawns = 0
    total_attached = 0
    total_unloc = 0
    coasting = []       # (track, ...) 本拍未匹配轨迹的待发状态，重获后不发
    for ts, frame_index, group in ticks:
        tick_counter[0] += 1
        # 修剪先行（评审 P2-5）：将死轨迹不再参与关联，其门内观测回池
        still = []
        for t in tracks:
            if (t.status == "unknown"
                    and t.coast > cfg.max_coast_frames + cfg.prune_after_ticks):
                pruned += 1
                dead_summary[t.tid] = {"region": t.region, "n_obs": t.n_obs,
                                       "last_status": "unknown"}
            else:
                still.append(t)
        tracks[:] = still
        for t in tracks:
            t.predict_to(ts, cfg.q_pos_mm2_per_s,
                         grow=(t.status != "unknown"))

        stream_obs = [o for c in sorted(group) for o in group[c]]
        usable = [o for o in stream_obs
                  if o.get("validity") in ("full", "truncated")
                  and o.get("chip_xy_mm") is not None
                  and (o.get("quality") is None
                       or o["quality"] >= cfg.min_quality)]
        unloc = [o for o in stream_obs if o.get("validity") == "unlocalizable"]


        # ---- 关联 ----
        pairs = []          # (track_idx, obs_idx, d2)
        cost = np.full((len(tracks), len(usable)), np.inf)
        for ti, t in enumerate(tracks):
            for oi, o in enumerate(usable):
                d2, ok = gated(t, o, ts)
                if ok:
                    cost[ti, oi] = d2
                    pairs.append((ti, oi, d2))
        assigned_t, assigned_o = {}, {}
        if len(tracks) and len(usable):
            if _HAS_SCIPY:
                # scipy 要求可行完全匹配；用大数占位、事后过滤，
                # 剩余未匹配轨迹/观测按各自分支处理。
                BIG = 1e12
                cost_f = np.where(np.isinf(cost), BIG, cost)
                rows, cols = linear_sum_assignment(cost_f)
                for r, c in zip(rows, cols):
                    if cost_f[r, c] < BIG:
                        assigned_t[r] = c
                        assigned_o[c] = r
            else:
                cand = sorted(pairs, key=lambda p: p[2])
                for ti, oi, _ in cand:
                    if ti not in assigned_t and oi not in assigned_o:
                        assigned_t[ti] = oi
                        assigned_o[oi] = ti

        # 歧义标记：同一观测在门内有 ≥2 条轨迹（竞争未定）
        obs_competition = {}
        for ti, oi, _ in pairs:
            obs_competition.setdefault(oi, set()).add(ti)
        ambiguous_obs = {oi for oi, s in obs_competition.items() if len(s) > 1}

        # ---- 附着：匈牙利一对一约束会把"轨迹数 < 观测数"时的多余观测挤出
        # 去——同一液滴的另一路观测落在本拍已匹配轨迹的门内时，应附着给
        # 该轨迹参与 B4 融合，而不是被生成抑制丢弃（否则 B4 退化为随机 B2）。
        # 门内有多条候选轨迹时取代价最小者并标记 identity_ambiguous。
        for oi, o in enumerate(usable):
            if oi in assigned_o:
                continue
            cands = []
            for ti in range(len(tracks)):
                d2, ok = gated(tracks[ti], o, ts)
                if ok:
                    cands.append((d2, ti))
            if not cands:
                continue
            cands.sort()
            _d2, ti = cands[0]
            if ti in assigned_t:
                assigned_o[oi] = ti
                if len(cands) > 1:
                    ambiguous_obs.add(oi)
                total_attached += 1

        # ---- 更新 ----
        for ti, t in enumerate(tracks):
            if ti in assigned_t:
                oi = assigned_t[ti]
                o = usable[oi]
                was_unknown = (t.status == "unknown")
                gated_obs = [usable[j] for j in range(len(usable))
                             if assigned_o.get(j) == ti]
                if cfg.match_mode == "b2_best" or len(gated_obs) == 1:
                    best = min(gated_obs,
                               key=lambda g: gated(t, g, ts)[0])
                    zx = np.array(best["chip_xy_mm"], dtype=np.float64)
                    Rb = np.array(best.get("cov_mm2") or cfg.default_cov_mm2,
                                  dtype=np.float64)
                    fused_xy, fused_cov = zx, Rb
                else:   # b4_fusion：门内逆协方差加权
                    Winv = np.zeros((2, 2))
                    wsum = np.zeros(2)    # 位置和向量：必须是 (2,)，(2,2) 会按行广播成重复行
                    for g in gated_obs:
                        Ri = np.array(g.get("cov_mm2") or cfg.default_cov_mm2,
                                      dtype=np.float64)
                        Ri_inv = _safe_inv(Ri)
                        Winv += Ri_inv
                        wsum += Ri_inv @ np.array(g["chip_xy_mm"],
                                                  dtype=np.float64)
                    fused_cov = _safe_inv(Winv)
                    fused_xy = fused_cov @ wsum
                if was_unknown:
                    # 统一恢复语义（评审 P2-4）：黑障后旧速度/σ_v 不可信，
                    # 与半径重获分支同样作废重学，不做大 dt 差分
                    t.vx = t.vy = 0.0
                    t.sigma_v = cfg.v_max_mm_s
                    t.prev_meas_xy = (float(fused_xy[0]), float(fused_xy[1]))
                else:
                    t.velocity_from(fused_xy[0], fused_xy[1], ts, cfg.velocity_alpha)
                t.x, t.y = float(fused_xy[0]), float(fused_xy[1])
                t.P = fused_cov
                t.status = "observed"
                t.coast = 0
                t.n_obs += 1
                t.sigma_v = max(cfg.v_max_mm_s / math.sqrt(t.n_obs),
                                cfg.v_max_mm_s * cfg.sigma_v_floor_frac)
                t.last_meas_ts = ts
                if o.get("region") in ("open", "closed"):
                    t.region = o["region"]
                sources = [g["obs_id"] for g in gated_obs]
                states.append(t.state_dict(
                    session_id=session_id, tick=frame_index, ts=ts,
                    ambiguous=(oi in ambiguous_obs),
                    sources=sources, fused_xy=fused_xy, fused_cov=fused_cov))
            else:
                became_unknown = False
                if t.status == "observed":
                    t.status = "predicted"
                    t.coast = 1
                elif t.status in ("predicted", "unknown"):
                    t.coast += 1
                    if t.status == "predicted" and t.coast > cfg.max_coast_frames:
                        t.status = "unknown"
                        t.vx = t.vy = 0.0     # 陈旧速度作废，重获后重新学习
                        became_unknown = True
                    elif (t.status == "unknown"
                          and t.coast > cfg.max_coast_frames + cfg.prune_after_ticks):
                        pruned += 1
                        dead_summary[t.tid] = {"region": t.region,
                                               "n_obs": t.n_obs,
                                               "last_status": "unknown"}
                        continue
                coasting.append((t, session_id, frame_index, ts,
                                 became_unknown))

        # ---- 新轨迹：未匹配观测先聚类（同簇=同一物理液滴的多路观测）----
        # 不聚类会让 C3/C5 的同一液滴在第 0 拍生成两条平行轨迹，
        # 之后每拍各领一路观测，永远并行（首跑实测教训）。
        unmatched = [usable[oi] for oi in range(len(usable))
                     if oi not in assigned_o]
        clusters = []
        for o in unmatched:
            z = np.array(o["chip_xy_mm"], dtype=np.float64)
            placed = False
            for cl in clusters:
                zc = np.mean([g["chip_xy_mm"] for g in cl], axis=0)
                if float(np.hypot(*(z - zc))) <= cfg.spawn_merge_mm:
                    cl.append(o)
                    placed = True
                    break
            if not placed:
                clusters.append([o])
        for cl in clusters:
            zc = np.mean([g["chip_xy_mm"] for g in cl], axis=0)
            # unknown 轨迹身份重获：黑障后预测位置不可信（速度已被噪声
            # 污染且无观测修正），匈牙利门不可依赖；改用固定半径近邻
            # 重关联——同一液滴恢复可见时接续原 ID，这是 M3 身份接续的兜底。
            unk_cands = sorted(
                (float(np.hypot(zc[0] - t.x, zc[1] - t.y)), t)
                for t in tracks if t.status == "unknown")
            reacquired = unk_cands[0][1] if unk_cands and                 unk_cands[0][0] <= cfg.reacquire_dist_mm else None
            reacquire_ambiguous = sum(1 for d, _t in unk_cands
                                      if d <= cfg.reacquire_dist_mm) > 1
            if reacquired is not None:
                pos = np.mean([g["chip_xy_mm"] for g in cl], axis=0)
                cov = np.array(cl[0].get("cov_mm2") or cfg.default_cov_mm2,
                               dtype=np.float64)
                t = reacquired
                t.x, t.y = float(pos[0]), float(pos[1])
                t.P = cov
                t.vx = t.vy = 0.0            # 黑障后速度作废，重新学习
                t.sigma_v = cfg.v_max_mm_s
                t.prev_meas_xy = (t.x, t.y)
                t.status = "observed"
                t.coast = 0
                t.n_obs += 1
                t.last_meas_ts = ts
                if cl[0].get("region") in ("open", "closed"):
                    t.region = cl[0]["region"]
                states.append(t.state_dict(
                    session_id=session_id, tick=frame_index, ts=ts,
                    ambiguous=reacquire_ambiguous,
                    sources=[g["obs_id"] for g in cl],
                    fused_xy=pos, fused_cov=cov))
                continue
            # 生成抑制：位置落在已有活跃轨迹 suppress_dist_mm 内的"未匹配"
            # 观测，是同一液滴被匈牙利一对一约束挤出来的冗余观测（或门边界
            # 抖动的漏网），不是新液滴——不建新轨迹。用固定物理距离而非
            # 马氏门：匹配门收紧后边界附近的第二路观测会漏出去。
            suppress = False
            for t in tracks:
                if t.status in ("observed", "predicted"):
                    if float(np.hypot(zc[0] - t.x, zc[1] - t.y)) \
                            <= cfg.suppress_dist_mm:
                        suppress = True
                        break
            if suppress:
                suppressed_spawns += 1
                continue
            if len(cl) == 1:
                pos = np.array(cl[0]["chip_xy_mm"], dtype=np.float64)
                cov = np.array(cl[0].get("cov_mm2") or cfg.default_cov_mm2,
                               dtype=np.float64)
            else:
                Winv = np.zeros((2, 2))
                wsum = np.zeros(2)
                for g in cl:
                    Ri = np.array(g.get("cov_mm2") or cfg.default_cov_mm2,
                                  dtype=np.float64)
                    Ri_inv = _safe_inv(Ri)
                    Winv += Ri_inv
                    wsum += Ri_inv @ np.array(g["chip_xy_mm"],
                                              dtype=np.float64)
                cov = _safe_inv(Winv)
                pos = cov @ wsum
            t = new_track(float(pos[0]), float(pos[1]), cov, ts,
                          cl[0].get("region"))
            states.append(t.state_dict(
                session_id=session_id, tick=frame_index, ts=ts,
                event="enter", sources=[g["obs_id"] for g in cl],
                fused_xy=pos, fused_cov=cov))

        # 未匹配轨迹的状态发射放在重获判定之后：被重获的轨迹本拍已是
        # observed（重获分支自己发状态），不再补发 unknown 态（避免同拍双发）
        for (t, sid_, fi_, ts_, became_unknown_) in coasting:
            if t.status == "observed":
                continue
            states.append(t.state_dict(
                session_id=sid_, tick=fi_, ts=ts_,
                event="leave" if became_unknown_ else None))
        coasting.clear()

        total_unloc += len(unloc)
    if tolerance_dropped:
        warnings.append(f"{tolerance_dropped} 帧在锚拍容差外被丢弃"
                        f"（不冒充同拍；如频繁出现应检查时钟偏移或加大容差）")
    if pruned:
        warnings.append(f"{pruned} 条 unknown 轨迹超过 {cfg.prune_after_ticks} "
                        f"拍未恢复，已从匹配中移除")
    if suppressed_spawns:
        warnings.append(f"{suppressed_spawns} 次新轨迹生成被抑制"
                        f"（位置落在活跃轨迹抑制半径内、附着后仍无归属的观测）")
    if total_attached:
        warnings.append(f"{total_attached} 个门内冗余观测已附着给已匹配轨迹"
                        f"参与融合（匈牙利一对一约束的剩余）")
    if total_unloc:
        warnings.append(f"{total_unloc} 个 unlocalizable 观测未参与定位"
                        f"（仅计可见性）")

    summary = dict(dead_summary)
    for t in tracks:
        summary[t.tid] = {"region": t.region, "n_obs": t.n_obs,
                          "last_status": t.status}
    return FusionResult(states=states, tracks=summary,
                        warnings=warnings, n_ticks=tick_counter[0],
                        anchor_camera_id=anchor_cam)
