"""
Pipeline: End-to-End Multi-Camera Detection, Pose, and Face Recognition System Orchestrator.

Architecture (Voyager SDK "Option A" - the SDK owns the video pipeline):

    cameras ──► CapacityPlanner ──► VoyagerRuntime (InferenceStream, 1 pipeline / feature group)
                                         │  decode (RK3588 MPP) → preprocess → INT8 on Metis AIPU
                                         │  → C++ decoders/NMS → OC-SORT tracker
                                         ▼
                              on_result(cam, FrameAnalysis)   (metadata only)
                                         │
             face DB matching · identity voting · LPR logging · zone crossing
                                         │
                              PreviewHub (render only what is being watched)

No model ever runs on the host CPU. Toggling face recognition / LPR changes the
network composition and triggers a re-plan; the pose/detector toggles only
control what is drawn (one YOLOv8-pose model provides boxes AND keypoints).
"""

from __future__ import annotations

import os
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.analytics.identity import TrackIdentityResolver
from src.render.preview import GRID, PreviewHub
from src.utils.face_db import FaceDatabase
from src.utils.face_history_db import FaceHistoryDatabase
from src.utils.activity_db import ActivityDatabase
from src.utils.plate_db import PlateDatabase
from src.utils.visualization import Visualizer
from src.voyager.capacity_planner import (
    PROFILES,
    TIER_BY_NAME,
    CameraSpec,
    CapacityBudgets,
    CapacityPlan,
    CapacityPlanner,
    normalize_rotation,
)
from src.voyager.result_parser import FrameAnalysis

# Models whose state changes the compiled network composition (=> re-plan).
NETWORK_FEATURES = {"face_recognizer": "face", "license_plate_recognizer": "lpr"}
MODEL_IDS = ("human_detector", "pose_estimator", "face_recognizer", "license_plate_recognizer", "zone_crossing")

# Legacy dashboard/config profile names -> capacity tiers.
LEGACY_PROFILE_MAP = {
    "high_precision": "high",
    "balanced": "standard",
    "ultra_light": "balanced",
    "yolo11_ultra_light": "balanced",
    "extreme_light": "economy",
}


def _res(v: Any, default: Tuple[int, int]) -> Tuple[int, int]:
    try:
        return int(v[0]), int(v[1])
    except Exception:
        return default


class MultiCameraPipeline:
    """Orchestrates multi-camera Voyager inference, analytics and preview rendering."""

    def __init__(self, config: Dict[str, Any], simulate: bool = False,
                 runtime_factory: Optional[Callable[..., Any]] = None,
                 config_path: Optional[str] = None):
        self.config = config
        self.config_path = config_path
        self.simulate = simulate

        print("==========================================================")
        print("  Initializing Axelera Metis Multi-Camera Pipeline System ")
        print("==========================================================")

        models_cfg = config.get("models", {}) or {}
        face_rec_enabled = models_cfg.get("face_recognizer", {}).get("enabled", False)
        self.enabled_models: Dict[str, bool] = {
            "human_detector":           models_cfg.get("human_detector", {}).get("enabled", True),
            "pose_estimator":           models_cfg.get("pose_estimator", {}).get("enabled", True),
            "face_recognizer":          face_rec_enabled,
            "license_plate_recognizer": models_cfg.get("license_plate_recognizer", {}).get("enabled", False),
            "zone_crossing":            config.get("zone_crossing", {}).get("enabled", False),
        }
        self.camera_model_overrides: Dict[str, Dict[str, bool]] = {}
        for cam in config.get("cameras", []) or []:
            ov = cam.get("features") or {}
            if ov:
                self.camera_model_overrides[cam["id"]] = {k: bool(v) for k, v in ov.items() if k in MODEL_IDS}

        self.match_threshold = float(models_cfg.get("face_recognizer", {}).get("match_threshold", 0.52))
        self.ambiguity_margin = float(models_cfg.get("face_recognizer", {}).get("ambiguity_margin", 0.03))
        v_thresh = config.get("voyager", {}).get("thresholds", {}) or {}
        self.face_conf = float(v_thresh.get("face_conf", 0.65))
        self.min_face_px = int(v_thresh.get("min_face_px", 48))
        self.require_person_body = bool(v_thresh.get("require_person_body", True))
        self.keypoint_guided = bool(models_cfg.get("face_recognizer", {}).get("keypoint_guided", True))
        self.plate_log_interval_s = float(models_cfg.get("license_plate_recognizer", {}).get("log_interval_s", 10.0))

        # ── Human Detector Filters ───────────────────────────────────────────
        human_cfg = models_cfg.get("human_detector", {}) or {}
        from src.analytics.human_filter import HumanDetectionFilter
        default_min_frames = 1 if simulate else 4
        self.person_conf = float(human_cfg.get("conf_threshold", v_thresh.get("person_conf", 0.55)))
        self.human_filter = HumanDetectionFilter(
            conf_threshold=self.person_conf,
            min_consecutive_frames=int(human_cfg.get("min_consecutive_frames", default_min_frames)),
            min_box_area=float(human_cfg.get("min_box_area", 0.0 if simulate else 1000.0)),
            min_height=float(human_cfg.get("min_height", 0.0 if simulate else 40.0)),
            max_aspect_ratio=float(human_cfg.get("max_aspect_ratio", 1.5)),
            min_aspect_ratio=float(human_cfg.get("min_aspect_ratio", 0.1)),
            exclusion_zones=human_cfg.get("exclusion_zones", {}),
            motion_gate_enabled=bool(human_cfg.get("motion_gate_enabled", True)),
            min_motion_ratio=float(human_cfg.get("min_motion_ratio", 0.03)),
            motion_warmup_frames=int(human_cfg.get("motion_warmup_frames", 0 if simulate else 30)),
            log_rejected_detections=bool(human_cfg.get("log_rejected_detections", False)),
            rejected_dir=human_cfg.get("rejected_dir", "data/rejected_detections"),
            downscale_width=int(human_cfg.get("motion_gate_downscale_width", 320)),
        )

        # ── Face Recognizer Settings ─────────────────────────────────────────
        face_cfg = models_cfg.get("face_recognizer", {}) or {}
        self.face_rec_min_size = int(face_cfg.get("min_face_size", self.min_face_px))
        self.face_rec_min_blur = float(face_cfg.get("min_blur_score", 0.0 if simulate else 15.0))
        self.face_rec_ema_alpha = float(face_cfg.get("ema_alpha", 0.3))
        self.face_rec_match_high = float(face_cfg.get("match_high_thresh", 0.55))
        self.face_rec_match_low = float(face_cfg.get("match_low_thresh", 0.45))
        self.face_align_5point = bool(face_cfg.get("align_5point", True))

        # ── License Plate Recognizer Settings ────────────────────────────────
        plate_cfg = models_cfg.get("license_plate_recognizer", {}) or {}
        self.sri_lanka_dmt = bool(plate_cfg.get("sri_lanka_dmt", True))
        self.two_line_aspect_thresh = float(plate_cfg.get("two_line_aspect_thresh", 2.2))
        self.plate_deskew_enabled = bool(plate_cfg.get("deskew_enabled", True))
        self.min_consensus_votes = int(plate_cfg.get("min_consensus_votes", 3))
        self.plate_window_s = float(plate_cfg.get("window_s", 2.0))
        self.reject_invalid_dmt = bool(plate_cfg.get("reject_invalid_dmt", True))

        # Hybrid CPU ONNX OCR worker (Apache 2.0 PP-OCR recognition-only)
        from anpr.anpr_worker import ANPRWorker
        self.anpr_worker = ANPRWorker(
            ocr_model_path=os.environ.get("OCR_MODEL_PATH") or plate_cfg.get("ocr_model_path"),
            ocr_dict_path=os.environ.get("OCR_DICT_PATH") or plate_cfg.get("ocr_dict_path"),
            ocr_workers=int(plate_cfg.get("ocr_workers", 2)),
            ocr_min_conf=float(plate_cfg.get("ocr_min_conf", 0.5)),
            plate_min_width_px=int(plate_cfg.get("plate_min_width_px", 80)),
            plate_blur_threshold=float(plate_cfg.get("plate_blur_threshold", 60.0)),
            plate_max_shots_per_track=int(plate_cfg.get("plate_max_shots_per_track", 5)),
            debug_save_crops=bool(plate_cfg.get("debug_save_crops", False)),
            debug_crops_dir=str(plate_cfg.get("debug_crops_dir", "./debug_crops")),
        )
        # Per-camera active plate tracks for IoU association & expiration finalization:
        # cam_id -> {track_key: {"bbox": [x1,y1,x2,y2], "last_seen": float}}
        self._active_plate_tracks: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._next_plate_track_seq: int = 1

        # ── Databases ────────────────────────────────────────────────────────
        self.face_db = FaceDatabase(
            db_path=config.get("face_db", {}).get("path", "data/face_db.json"),
            quiet=not face_rec_enabled,
        )
        self.face_history_db = FaceHistoryDatabase(
            db_path=config.get("face_db", {}).get("history_db_path", "data/face_history.db")
        )
        self.plate_db = PlateDatabase(db_path=config.get("plate_db", {}).get("path", "data/plate_db.json"))
        self.activity_db = ActivityDatabase(
            db_path=config.get("activity_db", {}).get("path", "data/activity_history.db"),
            incident_timeout_s=float(config.get("activity_db", {}).get("incident_timeout_s", 12.0))
        )

        # ── Analytics ────────────────────────────────────────────────────────
        self.identity = TrackIdentityResolver(
            decay=0.85,
            min_votes=1.0,
            switch_margin=1.4,
            ttl_s=10.0,
            hold_sec=3.0,
            max_bank_size=10,
            ema_alpha=self.face_rec_ema_alpha,
            match_high_thresh=self.face_rec_match_high,
            match_low_thresh=self.face_rec_match_low,
        )
        self._face_thumb_cache: Dict[Tuple[str, int], Tuple[float, str]] = {}
        self._zone_crossing: Optional[Any] = None
        if self.enabled_models["zone_crossing"]:
            self._ensure_zone_crossing()
        self._plate_last_logged: Dict[Tuple[str, str], float] = {}

        # ── Capacity planning ────────────────────────────────────────────────
        cap_cfg = config.get("capacity", {}) or {}
        self.performance_profile = self._normalise_profile(cap_cfg.get("profile", "auto"))
        self.planner = CapacityPlanner(CapacityBudgets.from_config(cap_cfg))
        self.plan: Optional[CapacityPlan] = None

        # ── Rendering ────────────────────────────────────────────────────────
        self.visualizer = Visualizer(config)
        pv = config.get("preview", {}) or {}
        self.preview = PreviewHub(
            renderer=lambda frame, packet: self.visualizer.draw_frame(frame=frame, **packet),
            preview_fps=pv.get("fps", 12), grid_fps=pv.get("grid_fps", 6),
            max_width=pv.get("max_width", 1280), jpeg_quality=pv.get("jpeg_quality", 75),
            display_aspect_ratio=pv.get("display_aspect_ratio", "auto"),
        )

        # ── Direct HDMI Output (DRM/KMS kmssink or Desktop Fullscreen Window) ─
        from src.render.hdmi_output import HdmiDisplayOutput
        self.hdmi = HdmiDisplayOutput(self.preview, config.get("hdmi", {}))

        # ── Runtime state ────────────────────────────────────────────────────
        self._state_lock = threading.RLock()
        self._latest: Dict[str, Dict[str, Any]] = {}  # cam -> {persons, faces, plates, ts}
        self.events: List[Dict[str, Any]] = []
        self._replan_lock = threading.Lock()
        self._replan_evt = threading.Event()
        self._replan_thread: Optional[threading.Thread] = None
        self._result_queue: queue.Queue = queue.Queue(maxsize=2)
        self._result_worker_thread: Optional[threading.Thread] = None
        self.is_running = False

        if runtime_factory is None:
            if simulate:
                from src.voyager.stream_runtime import SimulatedRuntime
                runtime_factory = lambda on_result, on_event: SimulatedRuntime(on_result, on_event)  # noqa: E731
            else:
                from src.voyager.stream_runtime import VoyagerRuntime
                vcfg = config.get("voyager", {}) or {}
                runtime_factory = lambda on_result, on_event: VoyagerRuntime(vcfg, on_result, on_event)  # noqa: E731
        self.runtime = runtime_factory(self._on_result, self._on_event)
        print(f"[PIPELINE] Inference backend: {self.runtime.backend}")

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _normalise_profile(profile: str) -> str:
        # Current tier names win: "balanced" is both a legacy alias and a tier.
        if profile in PROFILES:
            return profile
        profile = LEGACY_PROFILE_MAP.get(profile, profile)
        return profile if profile in PROFILES else "auto"

    def _ensure_zone_crossing(self):
        if self._zone_crossing is None:
            zones = self.config.get("zone_crossing", {}).get("zones", []) or []
            from src.analytics.zone_crossing import ZoneCrossingDetector
            self._zone_crossing = ZoneCrossingDetector(zones)

    def _camera_cfgs(self, enabled_only: bool = True) -> List[Dict[str, Any]]:
        cams = self.config.get("cameras", []) or []
        return [c for c in cams if c.get("enabled", True) or not enabled_only]

    def _camera_features(self, cam_id: str) -> frozenset:
        feats = set(feat for model, feat in NETWORK_FEATURES.items() if self.is_model_enabled(model, cam_id))
        if self.is_model_enabled("pose_estimator", cam_id):
            feats.add("pose")
        return frozenset(feats)

    def camera_specs(self) -> List[CameraSpec]:
        specs = []
        for c in self._camera_cfgs():
            specs.append(CameraSpec(
                id=c["id"],
                name=c.get("name", c["id"]),
                source=c["source"],
                source_sub=c.get("source_sub"),
                main_resolution=_res(c.get("main_resolution"), (1920, 1080)),
                sub_resolution=_res(c.get("sub_resolution"), (640, 360)),
                native_fps=float(c.get("native_fps", 25)),
                features=self._camera_features(c["id"]),
                transport=c.get("transport", "auto"),
                rotation=normalize_rotation(c.get("rotation", 0)),
            ))
        return specs

    # ─────────────────────────────────────────────────────────────────────────
    # Model enable/disable
    # ─────────────────────────────────────────────────────────────────────────

    def is_model_enabled(self, model_name: str, cam_id: Any = None) -> bool:
        """Checks whether a specific model is enabled globally or for a specific camera."""
        if cam_id and cam_id in self.camera_model_overrides:
            cam_overrides = self.camera_model_overrides[cam_id]
            if model_name in cam_overrides:
                return cam_overrides[model_name]
        return self.enabled_models.get(model_name, False)

    def set_model_enabled(self, model_name: str, enabled: bool, cam_id: Any = None):
        """Enables/disables a model globally or per camera. Face/LPR changes re-plan the network."""
        if model_name not in MODEL_IDS:
            raise ValueError(f"Unknown model '{model_name}'. Valid: {MODEL_IDS}")
        enabled = bool(enabled)
        if cam_id and cam_id != "all":
            self.camera_model_overrides.setdefault(cam_id, {})[model_name] = enabled
            print(f"[PIPELINE ADMIN] Model '{model_name}' on stream '{cam_id}' set to: {'ENABLED' if enabled else 'DISABLED'}")
        else:
            self.enabled_models[model_name] = enabled
            for overrides in self.camera_model_overrides.values():
                overrides.pop(model_name, None)
            print(f"[PIPELINE ADMIN] Model '{model_name}' globally set to: {'ENABLED' if enabled else 'DISABLED'}")

        if model_name == "zone_crossing" and enabled:
            self._ensure_zone_crossing()
        if model_name == "face_recognizer" and not enabled:
            self.identity.clear(None if not cam_id or cam_id == "all" else cam_id)
        if model_name in NETWORK_FEATURES or model_name == "pose_estimator":
            self.request_replan()

    def get_face_config(self) -> Dict[str, Any]:
        """Returns active face detection and recognition precision thresholds."""
        return {
            "match_threshold": self.match_threshold,
            "ambiguity_margin": self.ambiguity_margin,
            "face_conf": self.face_conf,
            "min_face_px": self.min_face_px,
            "require_person_body": self.require_person_body,
            "keypoint_guided": self.keypoint_guided,
        }

    def configure_face_recognizer(self, match_threshold: Optional[float] = None,
                                  face_conf: Optional[float] = None,
                                  min_face_px: Optional[int] = None,
                                  ambiguity_margin: Optional[float] = None,
                                  require_person_body: Optional[bool] = None,
                                  keypoint_guided: Optional[bool] = None) -> Dict[str, Any]:
        """Dynamically tunes face detector and recognition matching precision."""
        if match_threshold is not None:
            self.match_threshold = max(0.20, min(0.95, float(match_threshold)))
            if hasattr(self, "identity") and self.identity is not None:
                self.identity.match_high_thresh = self.match_threshold
                self.identity.match_low_thresh = max(0.20, self.match_threshold - 0.08)
        if ambiguity_margin is not None:
            self.ambiguity_margin = max(0.0, min(0.30, float(ambiguity_margin)))
        if face_conf is not None:
            self.face_conf = max(0.10, min(0.99, float(face_conf)))
        if min_face_px is not None:
            self.min_face_px = max(20, min(300, int(min_face_px)))
            self.face_rec_min_size = self.min_face_px
        if require_person_body is not None:
            self.require_person_body = bool(require_person_body)
        if keypoint_guided is not None:
            self.keypoint_guided = bool(keypoint_guided)
        print(f"[FACE TUNING] Updated config: match_thresh={self.match_threshold:.2f}, "
              f"ambiguity_margin={self.ambiguity_margin:.2f}, face_conf={self.face_conf:.2f}, "
              f"min_face_px={self.min_face_px}, require_body={self.require_person_body}, "
              f"keypoint_guided={self.keypoint_guided}")
        return self.get_face_config()

    # ─────────────────────────────────────────────────────────────────────────
    # Capacity planning
    # ─────────────────────────────────────────────────────────────────────────

    def compute_plan(self) -> CapacityPlan:
        return self.planner.plan(self.camera_specs(), self.performance_profile)

    def replan_now(self) -> CapacityPlan:
        """Re-plans synchronously and applies the plan to the runtime if running."""
        with self._replan_lock:
            plan = self.compute_plan()
            prev = self.plan
            self.plan = plan
            self.preview.set_camera_order([c.id for c in self.camera_specs()])
            self.preview.set_camera_aspect_ratios({
                c["id"]: c["display_aspect_ratio"]
                for c in self._camera_cfgs(False)
                if c.get("display_aspect_ratio")
            })
            if plan.overloaded:
                self._on_event(None, "warning", "Capacity overloaded: " + "; ".join(plan.reasons))
            if self.is_running and (prev is None or prev.signature != plan.signature):
                specs = {c.id: c for c in self.camera_specs()}
                self.runtime.apply_plan(plan, specs)
                print(f"[CAPACITY] tier={plan.tier.name} fps={plan.fps} cams={len(specs)} "
                      f"aipu={plan.aipu_utilization:.0%} decode={plan.decode_utilization:.0%} "
                      f"networks={plan.networks()}")
            return plan

    def request_replan(self) -> None:
        """Debounced asynchronous re-plan (stream rebuilds can take seconds)."""
        if not self.is_running:
            self.plan = self.compute_plan()
            return
        self._replan_evt.set()

    def _replan_worker(self):
        while self.is_running:
            if not self._replan_evt.wait(timeout=0.5):
                continue
            time.sleep(0.3)  # coalesce bursts of toggles
            self._replan_evt.clear()
            try:
                self.replan_now()
            except Exception as e:
                self._on_event(None, "error", f"Re-plan failed: {e}")

    def get_capacity_plan(self) -> Dict[str, Any]:
        plan = self.plan or self.compute_plan()
        d = plan.to_dict()
        d["profiles"] = list(PROFILES)
        d["camera_count"] = len(self._camera_cfgs())
        return d

    def set_performance_profile(self, profile: str) -> Dict[str, Any]:
        profile = self._normalise_profile(profile)
        self.performance_profile = profile
        self.config.setdefault("capacity", {})["profile"] = profile
        self._persist_config()
        self.request_replan()
        return self.get_capacity_plan()

    def reload_detector_model(self, model_profile: str, *args, detect_interval: Optional[int] = None, **kwargs):
        """Backward-compatible shim for the legacy detector-profile API."""
        self.set_performance_profile(model_profile)

    # ─────────────────────────────────────────────────────────────────────────
    # Camera management
    # ─────────────────────────────────────────────────────────────────────────

    def add_camera(self, cam_cfg: Dict[str, Any]) -> Dict[str, Any]:
        if not cam_cfg.get("source"):
            raise ValueError("Camera 'source' is required")
        cams = self.config.setdefault("cameras", [])
        cam_id = cam_cfg.get("id") or f"cam_{len(cams) + 1:02d}"
        if any(c["id"] == cam_id for c in cams):
            raise ValueError(f"Camera id '{cam_id}' already exists")
        entry = {"id": cam_id, "name": cam_cfg.get("name", cam_id), "enabled": cam_cfg.get("enabled", True),
                 "source": cam_cfg["source"]}
        for k in ("source_sub", "main_resolution", "sub_resolution", "native_fps", "features", "transport"):
            if cam_cfg.get(k) is not None:
                entry[k] = cam_cfg[k]
        entry["rotation"] = normalize_rotation(cam_cfg.get("rotation", 0))
        cams.append(entry)
        self._persist_config()
        self.request_replan()
        return entry

    def add_cameras_batch(self, cam_cfgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Add multiple cameras in a single batch, persisting config once and replanning once."""
        if not cam_cfgs:
            return []
        cams = self.config.setdefault("cameras", [])
        added = []
        for cam_cfg in cam_cfgs:
            if not cam_cfg.get("source"):
                raise ValueError("Camera 'source' is required for all batch entries")
            base_id = cam_cfg.get("id")
            if not base_id:
                idx = len(cams) + len(added) + 1
                base_id = f"cam_{idx:02d}"
                while any(c["id"] == base_id for c in cams) or any(c["id"] == base_id for c in added):
                    idx += 1
                    base_id = f"cam_{idx:02d}"
            else:
                if any(c["id"] == base_id for c in cams) or any(c["id"] == base_id for c in added):
                    raise ValueError(f"Camera id '{base_id}' already exists")

            entry = {
                "id": base_id,
                "name": cam_cfg.get("name", base_id),
                "enabled": cam_cfg.get("enabled", True),
                "source": cam_cfg["source"],
            }
            for k in ("source_sub", "main_resolution", "sub_resolution", "native_fps", "features", "transport"):
                if cam_cfg.get(k) is not None:
                    entry[k] = cam_cfg[k]
            entry["rotation"] = normalize_rotation(cam_cfg.get("rotation", 0))
            added.append(entry)

        cams.extend(added)
        self._persist_config()
        self.request_replan()
        return added

    def remove_camera(self, cam_id: str) -> bool:
        cams = self.config.get("cameras", []) or []
        keep = [c for c in cams if c["id"] != cam_id]
        if len(keep) == len(cams):
            return False
        self.config["cameras"] = keep
        self.camera_model_overrides.pop(cam_id, None)
        self.identity.clear(cam_id)
        with self._state_lock:
            self._latest.pop(cam_id, None)
        self._persist_config()
        self.request_replan()
        return True

    def set_camera_enabled(self, cam_id: str, enabled: bool) -> bool:
        for c in self.config.get("cameras", []) or []:
            if c["id"] == cam_id:
                c["enabled"] = bool(enabled)
                self._persist_config()
                self.request_replan()
                return True
        return False

    def set_camera_rotation(self, cam_id: str, rotation: Any) -> Optional[int]:
        """Updates a camera's clockwise image rotation (0, 90, 180, 270), persists config, and replans."""
        rot = normalize_rotation(rotation)
        for c in self.config.get("cameras", []) or []:
            if c["id"] == cam_id:
                c["rotation"] = rot
                self._persist_config()
                self.request_replan()
                return rot
        return None

    def get_camera_status(self) -> List[Dict[str, Any]]:
        out = []
        plan = self.plan
        for c in self._camera_cfgs(enabled_only=False):
            cid = c["id"]
            group = plan.group_for(cid) if plan else None
            state = self.runtime.camera_state.get(cid, "stopped" if not c.get("enabled", True) else "pending")
            with self._state_lock:
                latest_fs = self._latest.get(cid, {}).get("frame_size")
            out.append({
                "id": cid,
                "name": c.get("name", cid),
                "enabled": c.get("enabled", True),
                "fps": round(float(self.runtime.camera_fps.get(cid, 0.0)), 1),
                "is_opened": state == "live",
                "state": state,
                "stream": plan.camera_streams.get(cid) if plan else None,
                "network": group.network if group else None,
                "features": sorted(self._camera_features(cid)),
                "frame_size": list(latest_fs) if latest_fs else None,
                "rotation": normalize_rotation(c.get("rotation", 0)),
            })
        return out

    def _persist_config(self):
        if not self.config_path or not os.path.exists(self.config_path):
            return
        try:
            import yaml
            with open(self.config_path, "r") as f:
                disk = yaml.safe_load(f) or {}
            disk["cameras"] = self.config.get("cameras", [])
            disk.setdefault("capacity", {})["profile"] = self.performance_profile
            with open(self.config_path, "w") as f:
                yaml.safe_dump(disk, f, default_flow_style=False, sort_keys=False)
        except Exception as e:
            print(f"[CONFIG SAVE NOTICE] Failed to persist config: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # Result handling (runs on the runtime consumer thread - keep it light)
    # ─────────────────────────────────────────────────────────────────────────

    def _on_event(self, cam_id: Optional[str], kind: str, message: str):
        ev = {"ts": time.time(), "camera_id": cam_id, "type": kind, "message": message}
        with self._state_lock:
            self.events.append(ev)
            self.events = self.events[-200:]
        print(f"[RUNTIME {kind.upper()}]{' ' + cam_id if cam_id else ''} {message}")

    def _on_result(self, cam_id: str, fa: FrameAnalysis, get_image: Callable[[], Optional[np.ndarray]]):
        """Dispatches incoming inference results to the background pipeline worker queue.

        Decoupling Python metadata handling, thumbnail encoding, SQLite transactions,
        and JPEG compression from the runtime consumer thread ensures that the Axelera
        GStreamer streaming thread and Metis Level-Zero command queues are NEVER blocked,
        completely eliminating wait kernel timeouts (-1301) and command list aborts (-1402).
        """
        if self._result_worker_thread is not None and self._result_worker_thread.is_alive():
            if self._result_queue.full():
                try:
                    self._result_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._result_queue.put_nowait((cam_id, fa, get_image))
            except queue.Full:
                pass
        else:
            self._process_frame_result(cam_id, fa, get_image)

    def _result_consumer_loop(self) -> None:
        """Dedicated background pipeline worker thread for analytics, DB logging, and preview."""
        while self.is_running:
            try:
                item = self._result_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            cam_id, fa, get_image = item
            try:
                self._process_frame_result(cam_id, fa, get_image)
            except Exception:
                pass

    def _process_frame_result(self, cam_id: str, fa: FrameAnalysis, get_image: Callable[[], Optional[np.ndarray]]):
        now = fa.timestamp

        cached_frame: Optional[np.ndarray] = None

        def _get_frame():
            nonlocal cached_frame
            if cached_frame is None:
                cached_frame = get_image()
            return cached_frame

        persons = fa.persons
        if self.is_model_enabled("human_detector", cam_id):
            persons = self.human_filter.filter_persons(
                cam_id=cam_id,
                persons=persons,
                frame_size=fa.frame_size,
                now=now,
                get_frame=_get_frame,
            )
            fa.persons = persons
        track_ids = [p["track_id"] for p in persons if p["track_id"] is not None]

        # Faces → identities (vectorised gallery match + per-track voting)
        faces_out: List[Dict[str, Any]] = []
        face_det_on = self.is_model_enabled("face_detector", cam_id) or self.is_model_enabled("face_recognizer", cam_id)
        face_rec_on = self.is_model_enabled("face_recognizer", cam_id)

        def _crop_face_thumb(b):
            fr = _get_frame()
            if fr is None:
                return None
            try:
                import base64
                import cv2
                fh, fw = fr.shape[:2]
                bx = [b[0] * fw, b[1] * fh, b[2] * fw, b[3] * fh] if max(b) <= 1.05 and fw > 0 else b
                x1, y1, x2, y2 = map(int, bx)
                pw, ph = int((x2 - x1) * 0.15), int((y2 - y1) * 0.15)
                cx1, cy1 = max(0, x1 - pw), max(0, y1 - ph)
                cx2, cy2 = min(fw, x2 + pw), min(fh, y2 + ph)
                if cx2 > cx1 and cy2 > cy1:
                    crop = cv2.resize(fr[cy1:cy2, cx1:cx2], (112, 112))
                    _, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            except Exception:
                pass
            return None

        if fa.faces and face_det_on:
            min_face_px = int(self.min_face_px)
            face_conf_thresh = self.face_conf

            # Filter faces to eliminate false positives:
            # 1. Confidence threshold
            # 2. Aspect ratio (human-like bounding box, 0.48 <= w/h <= 1.42)
            # 3. Minimum pixel dimensions
            # 4. Body association: if require_person_body is True, face must belong to a detected person
            #    or have high detection confidence (>= 0.82) to avoid background texture false positives
            # Compute horizontal DAR scale factor so anamorphic NVR sub-streams (e.g. 704x576 PAL D1)
            # do not falsely fail face aspect-ratio checks due to horizontal pixel compression.
            from src.render.preview import resolve_display_aspect_ratio
            fw_ar, fh_ar = fa.frame_size if (fa.frame_size and fa.frame_size[0] > 0) else (0, 0)
            face_dar_sx = 1.0
            if fw_ar > 0 and fh_ar > 0:
                cam_dar_mode = self.preview._camera_aspect_ratios.get(cam_id, self.preview.default_aspect_ratio)
                target_dar = resolve_display_aspect_ratio(fw_ar, fh_ar, cam_dar_mode)
                if target_dar is not None:
                    face_dar_sx = target_dar / (float(fw_ar) / float(fh_ar))

            valid_faces = []
            for f in fa.faces:
                conf = float(f.get("confidence", 0.0))
                if conf < face_conf_thresh:
                    continue
                w_f = f["bbox"][2] - f["bbox"][0]
                h_f = f["bbox"][3] - f["bbox"][1]
                if w_f <= 0 or h_f <= 0:
                    continue
                aspect = float((w_f * face_dar_sx) / h_f)
                if aspect < 0.48 or aspect > 1.42:
                    continue
                if self.require_person_body and f.get("person_index") is None and conf < 0.82:
                    continue
                valid_faces.append(f)
            fa.faces = valid_faces

            def _face_px_dims(b: List[float]) -> Tuple[float, float]:
                if max(b) <= 1.05 and fw_ar > 0 and fh_ar > 0:
                    return (b[2] - b[0]) * fw_ar, (b[3] - b[1]) * fh_ar
                return (b[2] - b[0]), (b[3] - b[1])

            if face_rec_on:
                from src.analytics.face_align import align_face_5point, check_face_quality
                for f in fa.faces:
                    w_f, h_f = _face_px_dims(f["bbox"])
                    if f.get("embedding") is None and w_f >= min_face_px and h_f >= min_face_px:
                        fr = _get_frame()
                        if fr is not None:
                            fh, fw = fr.shape[:2]
                            b = f["bbox"]
                            bx = [b[0] * fw, b[1] * fh, b[2] * fw, b[3] * fh] if max(b) <= 1.05 and fw > 0 else b
                            x1, y1, x2, y2 = map(int, bx)
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(fw, x2), min(fh, y2)
                            if x2 > x1 and y2 > y1:
                                crop = fr[y1:y2, x1:x2]
                                passes_quality, _, _ = check_face_quality(
                                    crop,
                                    min_face_size=min(self.face_rec_min_size, min_face_px),
                                    min_blur_score=self.face_rec_min_blur,
                                )
                                if not passes_quality:
                                    continue

                                # 5-point landmark alignment if keypoints present
                                lms = f.get("landmarks") or f.get("keypoints")
                                if self.face_align_5point and lms is not None and len(lms) >= 5:
                                    crop = align_face_5point(crop, lms, output_size=(112, 112))

                                try:
                                    from src.utils.face_embedder_cpu import get_cpu_face_embedder
                                    net_dir = getattr(self.runtime, "networks_dir", None)
                                    embedder = get_cpu_face_embedder(net_dir)
                                    if embedder:
                                        f["embedding"] = embedder.embed_crop(crop)
                                except Exception:
                                    pass

            with_emb = [f for f in fa.faces if f.get("embedding") is not None
                        and _face_px_dims(f["bbox"])[0] >= min_face_px
                        and _face_px_dims(f["bbox"])[1] >= min_face_px] if face_rec_on else []
            matches = self.face_db.match_batch(
                np.stack([f["embedding"] for f in with_emb]),
                threshold=self.match_threshold,
                ambiguity_margin=self.ambiguity_margin
            ) if with_emb else []
            match_map = {id(f): (name, sim) for f, (name, sim) in zip(with_emb, matches)}
            cam_name = self._cam_name(cam_id)

            for f in fa.faces:
                w_f, h_f = _face_px_dims(f["bbox"])
                is_large_enough = (w_f >= min_face_px and h_f >= min_face_px)

                name, sim = match_map.get(id(f), ("Unknown", 0.0))
                tid = None
                if f["person_index"] is not None and f["person_index"] < len(persons):
                    tid = persons[f["person_index"]]["track_id"]
                if tid is not None and face_rec_on and is_large_enough:
                    name, sim = self.identity.update(
                        cam_id=cam_id,
                        track_id=tid,
                        name=name,
                        similarity=sim,
                        now=now,
                        embedding=f.get("embedding"),
                        face_db=self.face_db,
                    )
                    persons[f["person_index"]]["identity"] = name
                    persons[f["person_index"]]["similarity"] = sim

                # In-memory thumbnail caching per track to eliminate redundant OpenCV resize + base64 encoding
                thumb = None
                if face_rec_on and is_large_enough:
                    f_conf = float(f.get("confidence", 0.0))
                    cache_key = (cam_id, tid) if tid is not None else None
                    cached = self._face_thumb_cache.get(cache_key) if cache_key else None
                    if cached is None or f_conf > cached[0] + 0.1:
                        thumb = _crop_face_thumb(f["bbox"])
                        if cache_key and thumb:
                            self._face_thumb_cache[cache_key] = (f_conf, thumb)
                    else:
                        thumb = cached[1]

                faces_out.append({"bbox": f["bbox"], "name": name, "similarity": sim,
                                  "track_id": tid, "confidence": f.get("confidence", 0.0),
                                  "embedding": f.get("embedding"), "thumbnail": thumb})

                # Face logging to SQLite DB & real-time notification with deduplication
                if face_rec_on and is_large_enough:
                    is_known = bool(name and name != "Unknown" and sim >= self.match_threshold)
                    is_new, det_count, sighting = self.face_history_db.log_sighting(
                        camera_id=cam_id,
                        name=name if is_known else "Unidentified",
                        is_identified=is_known,
                        similarity=sim,
                        confidence=f.get("confidence", 0.0),
                        track_id=tid,
                        bbox=f["bbox"],
                        thumbnail=thumb,
                        embedding=f.get("embedding"),
                        timestamp=now,
                    )

                    with self._state_lock:
                        target_ev = None
                        if is_known:
                            for ev in reversed(self.events):
                                if ev.get("type") == "face" and ev.get("camera_id") == cam_id and ev.get("name") == name:
                                    if now - ev.get("ts", 0) <= 60.0:
                                        target_ev = ev
                                        break
                        else:
                            fid = sighting.get("face_id")
                            for ev in reversed(self.events):
                                if ev.get("type") == "face_unidentified" and ev.get("camera_id") == cam_id:
                                    if (fid and ev.get("face_id") == fid) or (tid is not None and ev.get("track_id") == tid):
                                        if now - ev.get("ts", 0) <= 60.0:
                                            target_ev = ev
                                            break

                        if target_ev is not None:
                            target_ev["detection_count"] = det_count
                            target_ev["ts"] = now
                            if is_known:
                                target_ev["similarity"] = max(target_ev.get("similarity", 0.0), sim)
                                target_ev["message"] = f"Recognized '{name}' ({sim * 100:.0f}%) on {cam_name}"
                            else:
                                target_ev["message"] = f"Unidentified face on {cam_name}"
                            if thumb and not target_ev.get("thumbnail"):
                                target_ev["thumbnail"] = thumb
                        else:
                            import uuid
                            new_ev = {
                                "id": "ev_" + uuid.uuid4().hex[:8],
                                "ts": now,
                                "camera_id": cam_id,
                                "type": "face" if is_known else "face_unidentified",
                                "message": f"Recognized '{name}' ({sim * 100:.0f}%) on {cam_name}" if is_known else f"Unidentified face on {cam_name}",
                                "name": name if is_known else "Unidentified",
                                "similarity": sim,
                                "detection_count": det_count,
                                "thumbnail": thumb,
                                "unidentified": not is_known,
                                "face_id": sighting.get("face_id"),
                                "track_id": tid,
                            }
                            self.events.append(new_ev)
                            self.events = self.events[-200:]

        if face_rec_on:
            # Keypoint-Guided Head Slicing & Track Continuity (Option 1)
            # When a tracked person doesn't have an explicit RetinaFace detection this frame
            # (e.g. turned head, glanced away, momentary blur), preserve track identity
            # and synthesize a keypoint-guided head ROI box.
            if self.keypoint_guided:
                assigned_p_indices = {f["person_index"] for f in fa.faces if f.get("person_index") is not None}
                fw, fh = fa.frame_size if (fa.frame_size and fa.frame_size[0] > 0) else (1920, 1080)

                for p_idx, person in enumerate(persons):
                    tid = person.get("track_id")
                    id_state = self.identity.get(cam_id, tid) if tid is not None else None
                    known_name, known_sim = id_state if id_state is not None else ("Unknown", 0.0)

                    if known_name != "Unknown":
                        person["identity"] = known_name
                        person["similarity"] = known_sim

                    # If this person did not receive a RetinaFace detection this frame but has a known identity:
                    if p_idx not in assigned_p_indices and known_name != "Unknown":
                        head_box = self._derive_head_bbox(person, fw, fh)
                        if head_box is not None:
                            w_h = head_box[2] - head_box[0]
                            h_h = head_box[3] - head_box[1]
                            if w_h >= 24 and h_h >= 24:
                                thumb = _crop_face_thumb(head_box)
                                faces_out.append({
                                    "bbox": head_box,
                                    "name": known_name,
                                    "similarity": known_sim,
                                    "track_id": tid,
                                    "confidence": float(person.get("confidence", 0.85)),
                                    "keypoint_guided": True,
                                    "thumbnail": thumb,
                                })

            self.identity.purge(cam_id, track_ids, now)
            # In-memory thumbnail cache maintenance
            for k in list(self._face_thumb_cache):
                if k[0] == cam_id and k[1] not in track_ids:
                    self._face_thumb_cache.pop(k, None)

        # Plates → async CPU ONNX OCR (ANPRWorker) + track expiration finalization
        lpr_on = self.is_model_enabled("license_plate_recognizer", cam_id)
        plates_out = fa.plates if lpr_on else []
        confirmed_plates = []
        cam_plate_tracks = self._active_plate_tracks.setdefault(cam_id, {})

        def _match_or_create_plate_track(p_dict: Dict[str, Any]) -> str:
            raw_tid = p_dict.get("track_id")
            bbox = p_dict.get("bbox")
            if raw_tid is not None:
                tk = f"{cam_id}:t{raw_tid}"
                cam_plate_tracks[tk] = {"bbox": bbox, "last_seen": now}
                return tk
            best_tk = None
            best_iou = 0.25
            if bbox and len(bbox) >= 4:
                bx1, by1, bx2, by2 = bbox[0], bbox[1], bbox[2], bbox[3]
                b_area = max(1.0, (bx2 - bx1) * (by2 - by1))
                for tk, info in cam_plate_tracks.items():
                    ob = info.get("bbox")
                    if not ob or len(ob) < 4:
                        continue
                    ix1 = max(bx1, ob[0])
                    iy1 = max(by1, ob[1])
                    ix2 = min(bx2, ob[2])
                    iy2 = min(by2, ob[3])
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        o_area = max(1.0, (ob[2] - ob[0]) * (ob[3] - ob[1]))
                        iou = inter / (b_area + o_area - inter)
                        if iou > best_iou:
                            best_iou = iou
                            best_tk = tk
            if best_tk is None:
                best_tk = f"{cam_id}:p{self._next_plate_track_seq}"
                self._next_plate_track_seq += 1
            cam_plate_tracks[best_tk] = {"bbox": bbox, "last_seen": now}
            return best_tk

        for p in plates_out:
            track_key = _match_or_create_plate_track(p)
            p["track_id"] = track_key

            # Feed detected plate bbox into non-blocking CPU OCR worker
            bbox = p.get("bbox")
            if bbox and len(bbox) >= 4 and self.anpr_worker.engine.is_ready:
                fr = _get_frame()
                if fr is not None:
                    self.anpr_worker.submit(
                        track_id=track_key,
                        frame_bgr=fr,
                        bbox=bbox,
                        det_conf=float(p.get("confidence", 0.0)),
                        meta={"camera_id": cam_id},
                    )

            # Attach live voted plate from CPU OCR if available
            voted = self.anpr_worker.get_best(track_key)
            if voted.get("plate"):
                p["plate_text"] = voted["plate"]
                p["province"] = voted.get("province")
                p["vote_count"] = voted["valid_frames"]
                p["confirmed"] = voted["valid_frames"] >= self.min_consensus_votes
                confirmed_plates.append(p)
                continue

            # Fallback for pre-populated plate_text (e.g. SimulatedRuntime)
            raw_text = p.get("plate_text", "")
            if len(raw_text) >= 2:
                fused_text, fused_conf = self.plate_db.fuse_plate(
                    cam_id=cam_id,
                    plate_text=raw_text,
                    confidence=p.get("confidence", 0.0),
                    now=now,
                    window_s=self.plate_window_s,
                    vehicle_id=p.get("track_id"),
                    sri_lanka_dmt=self.sri_lanka_dmt,
                    min_consensus_votes=self.min_consensus_votes,
                )
                p["plate_text"] = fused_text
                p["confidence"] = fused_conf

                vote_count = self.plate_db.get_vote_count(cam_id, p.get("track_id"))
                p["vote_count"] = vote_count

                if self.sri_lanka_dmt and self.reject_invalid_dmt:
                    from src.analytics.plate_dmt import DMT_PLATE_REGEX
                    if not DMT_PLATE_REGEX.match(fused_text):
                        continue

                if vote_count >= self.min_consensus_votes:
                    p["confirmed"] = True
                    confirmed_plates.append(p)
                    key = (cam_id, fused_text)
                    if now - self._plate_last_logged.get(key, 0.0) >= self.plate_log_interval_s:
                        self._plate_last_logged[key] = now
                        self.plate_db.log_plate(fused_text, cam_id, fused_conf, 1.0, now=now)
                else:
                    p["confirmed"] = False
                    confirmed_plates.append(p)
            else:
                confirmed_plates.append(p)

        # Finalize expired plate tracks and emit finalized plate events
        if lpr_on and cam_plate_tracks:
            expired_keys = [
                tk for tk, info in list(cam_plate_tracks.items())
                if (now - float(info.get("last_seen", 0.0))) > self.plate_window_s
            ]
            for tk in expired_keys:
                cam_plate_tracks.pop(tk, None)
                final = self.anpr_worker.finalize_track(tk)
                plate_str = final.get("plate")
                if plate_str:
                    avg_c = final["confidence_sum"] / max(1, final["valid_frames"])
                    key = (cam_id, plate_str)
                    if now - self._plate_last_logged.get(key, 0.0) >= self.plate_log_interval_s:
                        self._plate_last_logged[key] = now
                        self.plate_db.log_plate(plate_str, cam_id, min(1.0, avg_c), 1.0, now=now)
                        self._record_event(
                            cam_id,
                            "plate",
                            f"Plate {plate_str}" + (f" ({final['province']})" if final.get("province") else ""),
                        )
        plates_out = confirmed_plates

        # Zone crossing on tracked centroids (zones are defined in main-stream pixels)
        zone_on = self.is_model_enabled("zone_crossing", cam_id) and self._zone_crossing is not None
        if zone_on and self._zone_crossing.has_zones_for_camera(cam_id):
            sx, sy = self._zone_scale(cam_id, fa.frame_size)
            for p in persons:
                if p["track_id"] is not None:
                    b = p["bbox"]
                    self._zone_crossing.update(cam_id, p["track_id"],
                                               ((b[0] + b[2]) / 2.0 * sx, (b[1] + b[3]) / 2.0 * sy))
            self._zone_crossing.purge_stale_tracks(cam_id, track_ids)

        # Activity Log Tracking: correlate multi-modal human, face, and plate events
        try:
            self.activity_db.record_frame_activity(
                camera_id=cam_id,
                now=now,
                persons=persons,
                faces=faces_out,
                plates=plates_out,
                get_frame=_get_frame,
            )
        except Exception as e:
            pass

        with self._state_lock:
            self._latest[cam_id] = {"ts": now, "persons": len(persons), "faces": faces_out,
                                    "faces_detected": len(faces_out),
                                    "known_faces": sum(1 for f in faces_out if f["name"] != "Unknown"),
                                    "plates": len(plates_out), "frame_size": fa.frame_size}

        # Preview: only download/draw the frame when somebody is watching
        if self.preview.wants_frame(cam_id, now):
            frame = cached_frame if cached_frame is not None else get_image()
            if frame is not None:
                self.preview.submit(cam_id, frame, self._render_packet(cam_id, persons, faces_out, plates_out,
                                                                       zone_on, fa.frame_size))

    def _zone_scale(self, cam_id: str, frame_size: Tuple[int, int]) -> Tuple[float, float]:
        """Factor mapping decoded-frame pixels to main-stream pixels (zone coordinates)."""
        fw, fh = frame_size
        if not fw or not fh:
            return 1.0, 1.0
        cam_cfg = next((c for c in self._camera_cfgs(False) if c["id"] == cam_id), {})
        mw, mh = _res(cam_cfg.get("main_resolution"), (fw, fh))
        return mw / fw, mh / fh

    def _render_packet(self, cam_id, persons, faces, plates, zone_on, frame_size=(0, 0)) -> Dict[str, Any]:
        show_boxes = self.is_model_enabled("human_detector", cam_id)
        show_pose = self.is_model_enabled("pose_estimator", cam_id)
        cam_cfg = next((c for c in self._camera_cfgs(False) if c["id"] == cam_id), {})
        return {
            "detections": [{"bbox": p["bbox"], "confidence": p["confidence"], "track_id": p["track_id"]}
                           for p in persons] if show_boxes else [],
            "poses": [{"keypoints": p["keypoints"]} for p in persons
                      if p.get("keypoints") is not None] if show_pose else [],
            "faces": [{"bbox": f["bbox"], "name": f["name"], "similarity": f["similarity"]} for f in faces],
            "plates": plates,
            "zones": self._scaled_zones(cam_id, frame_size) if zone_on else [],
            "zone_counts": self._zone_crossing.get_zone_counts(cam_id) if zone_on else {},
            "stream_title": cam_cfg.get("name", cam_id),
            "fps": float(self.runtime.camera_fps.get(cam_id, 0.0)),
        }

    def _scaled_zones(self, cam_id: str, frame_size: Tuple[int, int]) -> List[Dict[str, Any]]:
        zones = self._zone_crossing.get_zones_for_camera(cam_id)
        sx, sy = self._zone_scale(cam_id, frame_size)
        if sx == 1.0 and sy == 1.0:
            return zones
        return [dict(z, points=[[int(x / sx), int(y / sy)] for x, y in z.get("points", [])]) for z in zones]

    # ─────────────────────────────────────────────────────────────────────────
    # Enrollment
    # ─────────────────────────────────────────────────────────────────────────

    def enroll_identity(self, name: str, image: Optional[np.ndarray] = None,
                        cam_id: Optional[str] = None) -> Tuple[bool, str]:
        """Enrolls from an uploaded image (runs RetinaFace+FaceNet on the AIPU) or from
        the largest face currently visible on ``cam_id`` (no extra inference)."""
        if not name:
            return False, "Identity name is required"
        if image is None and not self.is_model_enabled("face_recognizer"):
            return False, "Face recognition must be enabled to enroll directly from the live camera stream."
        emb = None
        thumb = None
        if image is not None:
            try:
                emb = self.runtime.embed_face_image(image)
                import base64
                import cv2
                ih, iw = image.shape[:2]
                crop_sz = min(ih, iw)
                cy, cx = ih // 2, iw // 2
                crop = image[max(0, cy - crop_sz // 2):min(ih, cy + crop_sz // 2),
                             max(0, cx - crop_sz // 2):min(iw, cx + crop_sz // 2)]
                resized = cv2.resize(crop, (112, 112))
                _, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                thumb = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            except Exception as e:
                return False, f"Enrollment inference failed: {e}"
            if emb is None:
                return False, "No face detected in the image"
        else:
            with self._state_lock:
                cams = [cam_id] if cam_id and cam_id != "all" else list(self._latest)
                faces = [f for c in cams for f in self._latest.get(c, {}).get("faces", [])
                         if f.get("embedding") is not None]
            if not faces:
                return False, "No face with an embedding is currently visible (is face recognition enabled?)"
            best = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
            emb = best["embedding"]
            thumb = best.get("thumbnail")
        self.face_db.add_identity(name, emb, thumbnail=thumb)
        return True, f"Successfully enrolled '{name}'."

    def enroll_unidentified_face(self, face_id: str, name: str) -> Tuple[bool, str]:
        """Enrolls an unidentified face profile from SQLite history by its face_id."""
        if not name or not name.strip():
            return False, "Identity name is required"
        name = name.strip()
        emb = self.face_history_db.get_unidentified_embedding(face_id)
        if emb is None:
            return False, f"No face embedding found for unidentified face '{face_id}'"
        emb_arr = np.asarray(emb, dtype=np.float32)
        unid = self.face_history_db.get_unidentified_face(face_id)
        thumb = unid.get("thumbnail") if unid else None
        self.face_db.add_identity(name, emb_arr, thumbnail=thumb)
        self.face_history_db.enroll_unidentified_face(face_id, name)
        with self._state_lock:
            for ev in self.events:
                if ev.get("face_id") == face_id:
                    ev["type"] = "face"
                    ev["unidentified"] = False
                    ev["name"] = name
                    ev["message"] = f"Enrolled identity '{name}'"
        return True, f"Successfully enrolled '{name}'."

    def _cam_name(self, cam_id: str) -> str:
        for c in self.config.get("cameras", []) or []:
            if c.get("id") == cam_id:
                return c.get("name", cam_id)
        return cam_id

    @staticmethod
    def _derive_head_bbox(person: Dict[str, Any], frame_w: int, frame_h: int) -> Optional[List[float]]:
        """
        Derives an accurate head/face bounding box using human pose keypoints
        (nose, eyes, ears) or upper-body anatomical prior.
        """
        pb = person.get("bbox")
        if not pb or len(pb) != 4:
            return None
        px1, py1, px2, py2 = pb
        pw, ph = px2 - px1, py2 - py1
        if pw <= 0 or ph <= 0:
            return None

        kpts = person.get("keypoints")
        # COCO-17 keypoints: 0=nose, 1=left_eye, 2=right_eye, 3=left_ear, 4=right_ear
        if kpts is not None and isinstance(kpts, np.ndarray) and kpts.shape[0] >= 5:
            head_k = kpts[:5]
            valid = head_k[head_k[:, 2] > 0.25]
            if len(valid) >= 2:
                # Keypoint-derived head box around facial landmarks
                vx_min = float(np.min(valid[:, 0]))
                vx_max = float(np.max(valid[:, 0]))
                vy_min = float(np.min(valid[:, 1]))
                vy_max = float(np.max(valid[:, 1]))
                cx = (vx_min + vx_max) / 2.0
                cy = (vy_min + vy_max) / 2.0
                span_w = max(vx_max - vx_min, pw * 0.18)
                span_h = max(vy_max - vy_min, ph * 0.12)
                hw = max(span_w * 1.6, 28.0)
                hh = max(span_h * 1.8, hw * 1.15)
                x1 = max(float(px1), cx - hw / 2.0)
                x2 = min(float(px2), cx + hw / 2.0)
                y1 = max(float(py1), cy - hh * 0.45)
                y2 = min(float(py2), cy + hh * 0.55)
                return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]

        # Fallback: Anatomical upper body head prior (top ~22% of human box)
        hw = pw * 0.45
        hh = ph * 0.22
        cx = (px1 + px2) / 2.0
        x1 = max(0.0, cx - hw / 2.0)
        x2 = min(float(frame_w), cx + hw / 2.0)
        y1 = max(0.0, float(py1))
        y2 = min(float(frame_h), float(py1) + hh)
        return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]

    # ─────────────────────────────────────────────────────────────────────────
    # Status
    # ─────────────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        with self._state_lock:
            latest = dict(self._latest)
        face_rec_on = self.is_model_enabled("face_recognizer")
        return {
            "persons": sum(v["persons"] for v in latest.values()),
            "faces_recognized": sum(v["known_faces"] for v in latest.values()) if face_rec_on else 0,
            "plates": sum(v["plates"] for v in latest.values()),
            "total_fps": round(sum(self.runtime.camera_fps.values()), 1),
        }

    def get_runtime_metrics(self) -> Dict[str, Any]:
        return self.runtime.metrics()

    def get_models_status(self) -> List[Dict[str, Any]]:
        """Returns status and specs of all inference models / analytics."""
        plan = self.plan or self.compute_plan()
        backend = self.runtime.backend
        pose_model = plan.tier.pose_model
        pose_label = "YOLOv8s-Pose" if pose_model == "yolov8spose" else "YOLOv8n-Pose"
        cadence = f"{plan.fps} FPS/camera ({plan.tier.name})"
        res = "640x640" + (" + SAHI tiles" if plan.tier.tiling else "")
        running = self.is_running
        zone_count = len(self.config.get("zone_crossing", {}).get("zones", []) or [])

        def st(mid):
            return self.is_model_enabled(mid)

        return [
            {
                "id": "human_detector", "name": f"{pose_label} Person Detector", "task": "Object Detection",
                "description": "Person boxes from the shared YOLOv8-pose model (INT8 on Metis) + OC-SORT tracking",
                "enabled": st("human_detector"), "inferencing": running, "backend": backend,
                "weights": f"{pose_model} (INT8 PTQ .axm)", "input_size": [640, 640], "resolution": res,
                "conf_threshold": self.person_conf,
                "fps_cadence": cadence, "model_profile": self.performance_profile, "capacity": plan.to_dict(),
                "icon": "user-check", "category": "primary",
            },
            {
                "id": "pose_estimator", "name": f"{pose_label} Keypoints", "task": "Pose Estimation",
                "description": "17-keypoint skeletons from the same model pass (toggle controls overlay only)",
                "enabled": st("pose_estimator"), "inferencing": running, "backend": backend,
                "weights": f"{pose_model} (INT8 PTQ .axm)", "input_size": [640, 640],
                "fps_cadence": cadence, "icon": "activity", "category": "primary",
            },
            {
                "id": "face_recognizer", "name": "RetinaFace + FaceNet Recognizer", "task": "Biometric Identification",
                "description": "RetinaFace detection → face alignment → 512-d FaceNet embeddings on Metis",
                "enabled": st("face_recognizer"), "inferencing": running and st("face_recognizer"),
                "backend": backend, "weights": "retinaface-mb0.25 + facenet-vggface2 (INT8)",
                "input_size": [160, 160], "match_threshold": self.match_threshold,
                "fps_cadence": cadence, "icon": "smile", "category": "primary",
            },
            {
                "id": "license_plate_recognizer", "name": "License Plate Recognition", "task": "OCR / Identification",
                "description": "YOLOv8n plate detector → LPRNet OCR on Metis (zoo weights trained on CCPD plates)",
                "enabled": st("license_plate_recognizer"),
                "inferencing": running and st("license_plate_recognizer"), "backend": backend,
                "weights": "yolov8n-license-plate (Metis) + PP-OCR ONNX (CPU)", "input_size": [640, 640],
                "fps_cadence": cadence, "icon": "hash", "category": "model_zoo",
            },
            {
                "id": "zone_crossing", "name": "Zone Crossing Detection", "task": "Analytics",
                "description": f"Line/polygon crossing on OC-SORT tracks — {zone_count} zone(s) configured",
                "enabled": st("zone_crossing"), "inferencing": running and st("zone_crossing"),
                "backend": "rule_based", "weights": "N/A (rule-based)", "zone_count": zone_count,
                "icon": "layers", "category": "analytics",
            },
        ]

    # ─────────────────────────────────────────────────────────────────────────
    # Lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    def get_hdmi_status(self) -> Dict[str, Any]:
        return self.hdmi.status()

    def configure_hdmi(self, enabled: Optional[bool] = None, view: Optional[str] = None) -> Dict[str, Any]:
        """Enables/disables HDMI display output or switches the live HDMI view ('grid' or cam_id)."""
        if view is not None:
            self.hdmi.set_view(view)
            self.config.setdefault("hdmi", {})["view"] = self.hdmi.view
        if enabled is not None:
            en = bool(enabled)
            self.config.setdefault("hdmi", {})["enabled"] = en
            if en and self.is_running:
                self.hdmi.start()
            elif not en:
                self.hdmi.stop()
        return self.hdmi.status()

    def start(self):
        """Plans capacity and starts the inference runtime."""
        self.is_running = True
        self.plan = None
        try:
            self.replan_now()
        except Exception:
            self.is_running = False
            raise
        self._replan_thread = threading.Thread(target=self._replan_worker, name="replan", daemon=True)
        self._replan_thread.start()
        self._result_worker_thread = threading.Thread(target=self._result_consumer_loop, name="pipeline_worker", daemon=True)
        self._result_worker_thread.start()
        if self.hdmi.enabled and not self.simulate:
            self.hdmi.start()
        print("[PIPELINE SUCCESS] System initialized and actively processing streams.")

    def stop(self):
        """Stops the processing pipeline."""
        self.is_running = False
        self._replan_evt.set()
        try:
            self.hdmi.stop()
        except Exception:
            pass
        try:
            self.anpr_worker.stop()
        except Exception:
            pass
        try:
            self._result_queue.put_nowait(None)
        except Exception:
            pass
        if self._result_worker_thread is not None and self._result_worker_thread.is_alive():
            try:
                self._result_worker_thread.join(timeout=1.0)
            except Exception:
                pass
        try:
            self.runtime.stop()
        finally:
            try:
                self.face_history_db.close()
            except Exception:
                pass
            try:
                self.plate_db.close()
            except Exception:
                pass
            try:
                self.activity_db.close()
            except Exception:
                pass
            self.preview.stop()
