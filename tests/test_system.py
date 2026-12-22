"""
Unit tests for Axelera Metis Multi-Camera System components.

Runs without Metis hardware or the Voyager SDK: the pipeline uses SimulatedRuntime
and the result parser is exercised with lightweight fakes of the SDK meta classes.
"""

import datetime
import os
import shutil
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace

import numpy as np
import yaml

from src.analytics.identity import TrackIdentityResolver
from src.pipeline import MultiCameraPipeline
from src.utils.face_db import FaceDatabase
from src.utils.visualization import Visualizer
from src.voyager.capacity_planner import (
    TIERS,
    CameraSpec,
    CapacityBudgets,
    CapacityPlanner,
    tile_count,
)
from src.voyager.network_builder import (
    TASK_FACE_EMB,
    TASK_FACES,
    TASK_PERSONS,
    TASK_PLATE_TEXT,
    TASK_PLATES,
    TASK_TRACKS,
    BuildOptions,
    NetworkSpec,
    all_specs,
    build_network,
    face_enroll_spec_yaml,
    write_network,
)
from src.voyager.result_parser import assign_faces_to_persons, iou_matrix, parse_frame_result
from src.web.server import WebServer

TIER_RANK = {t.name: i for i, t in enumerate(TIERS)}


def _cams(n, feats=frozenset(), sub=True):
    return [CameraSpec(f"cam_{i:02d}", f"Cam {i}", f"rtsp://cam{i}/main",
                       f"rtsp://cam{i}/sub" if sub else None, features=feats) for i in range(n)]


def _sim_config(tmpdir, n_cams=2, face=True, lpr=False):
    return {
        "cameras": [{"id": f"cam_{i:02d}", "name": f"Cam {i}", "enabled": True,
                     "source": f"rtsp://cam{i}/main", "source_sub": f"rtsp://cam{i}/sub"} for i in range(n_cams)],
        "models": {"human_detector": {"enabled": True}, "pose_estimator": {"enabled": True},
                   "face_recognizer": {"enabled": face, "match_threshold": 0.5},
                   "license_plate_recognizer": {"enabled": lpr}},
        "face_db": {"path": os.path.join(tmpdir, "face_db.json")},
        "plate_db": {"path": os.path.join(tmpdir, "plate_db.json")},
        "capacity": {"profile": "auto"},
        "preview": {"fps": 30, "grid_fps": 30},
    }


class TestNetworkBuilder(unittest.TestCase):

    def test_all_specs_valid(self):
        specs = all_specs()
        self.assertEqual(len(specs), 8)
        self.assertEqual(len({s.name for s in specs}), 8)
        for spec in specs:
            net = build_network(spec)
            self.assertEqual(net["name"], spec.name)
            self.assertEqual(NetworkSpec.from_name(spec.name), spec)
            tasks = [next(iter(t)) for t in net["pipeline"]]
            self.assertEqual(tasks[:2], [TASK_PERSONS, TASK_TRACKS])
            self.assertEqual(TASK_FACES in tasks, spec.face)
            self.assertEqual(TASK_FACE_EMB in tasks, spec.face and not spec.lpr)
            self.assertEqual(TASK_PLATES in tasks, spec.lpr)
            # Legacy Axelera zoo LPRNet OCR node is replaced by async host CPU ONNX OCR
            self.assertNotIn(TASK_PLATE_TEXT, tasks)
            # every referenced model is defined, and AIPU cores strictly equal the 4 Metis cores
            for t in net["pipeline"]:
                self.assertIn(next(iter(t.values()))["model_name"], net["models"])
            cores = [m["extra_kwargs"]["aipu_cores"] for k, m in net["models"].items() if k != "tracker"]
            self.assertTrue(all(c >= 1 for c in cores))
            self.assertEqual(sum(cores), 4)
            for m in net["models"].values():
                if "dataset" in m:
                    self.assertIn(m["dataset"], net["datasets"])

    def test_yaml_round_trip_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal = os.path.join(tmp, "cal")
            os.makedirs(cal)
            opts = BuildOptions(calibration_dir=cal, person_conf=0.33)
            path = write_network(NetworkSpec("yolov8spose", face=True, lpr=True), tmp, opts)
            text = open(path).read()
            self.assertIn("- torch-totensor:\n", text)  # bare operator keys, Voyager style
            data = yaml.safe_load(text)
            self.assertEqual(data["datasets"]["CocoDataset-keypoint-COCO2017"]["repr_imgs_dir_path"],
                             os.path.realpath(cal))
            self.assertIn("WiderFace", data["datasets"])
            self.assertIn("CocoDataset-LicensePlate", data["datasets"])
            self.assertNotIn("LFWTorchvisionPeople", data["datasets"])  # FaceNet on CPU for 4-core Metis limit
            dec = data["pipeline"][0][TASK_PERSONS]["postprocess"][0]["decodeyolopose"]
            self.assertAlmostEqual(dec["conf_threshold"], 0.33)

            # In face-only network, FaceNet is on AIPU and uses LFWTorchvisionPeople without camera calibration
            path_face = write_network(NetworkSpec("yolov8spose", face=True, lpr=False), tmp, opts)
            data_face = yaml.safe_load(open(path_face).read())
            self.assertNotIn("repr_imgs_dir_path", data_face["datasets"]["LFWTorchvisionPeople"])

    def test_enroll_network(self):
        net = face_enroll_spec_yaml()
        self.assertEqual([next(iter(t)) for t in net["pipeline"]], [TASK_FACES, TASK_FACE_EMB])
        self.assertEqual(len(net["models"]), 2)

    def test_core_allocation_capped_at_four(self):
        from src.voyager.network_builder import _allocate_cores
        # Single model: all 4 cores
        self.assertEqual(_allocate_cores(["yolov8spose"]), {"yolov8spose": 4})
        # Pose + Face (3 models): 2 + 1 + 1 = 4 cores
        c3_face = _allocate_cores(["yolov8spose", "retinaface", "facenet"])
        self.assertEqual(sum(c3_face.values()), 4)
        self.assertEqual(c3_face["yolov8spose"], 2)
        # Pose + LPR (3 models): 2 + 1 + 1 = 4 cores
        c3_lpr = _allocate_cores(["yolov8spose", "plate_detector", "lprnet"])
        self.assertEqual(sum(c3_lpr.values()), 4)
        self.assertEqual(c3_lpr["yolov8spose"], 2)
        # Pose + Face + LPR on AIPU (4 models): 1 + 1 + 1 + 1 = 4 cores
        c4 = _allocate_cores(["yolov8spose", "retinaface", "plate_detector", "lprnet"])
        self.assertEqual(sum(c4.values()), 4)
        self.assertEqual(c4, {"yolov8spose": 1, "retinaface": 1, "plate_detector": 1, "lprnet": 1})
        # Even with 5 models directly passed, sum must strictly be <= 4
        c5 = _allocate_cores(["yolov8spose", "retinaface", "facenet", "plate_detector", "lprnet"])
        self.assertLessEqual(sum(c5.values()), 4)
        self.assertEqual(sum(c5.values()), 4)


class TestCapacityPlanner(unittest.TestCase):

    def test_tile_count(self):
        self.assertEqual(tile_count((640, 360), 10), 1)
        self.assertEqual(tile_count((1920, 1080), 10), 4 * 2 + 1)

    def test_degrades_monotonically_with_camera_count(self):
        planner = CapacityPlanner()
        for feats in (frozenset(), frozenset({"face"}), frozenset({"face", "lpr"})):
            prev_rank, prev_fps = -1, 999
            for n in range(1, 16):
                plan = planner.plan(_cams(n, feats))
                rank = TIER_RANK[plan.tier.name]
                self.assertGreaterEqual(rank, prev_rank, f"{feats} n={n}")
                if rank == prev_rank:
                    self.assertLessEqual(plan.fps, prev_fps)
                prev_rank, prev_fps = rank, plan.fps
                self.assertLessEqual(plan.aipu_utilization, planner.budgets.target_utilization + 1e-6)
                self.assertFalse(plan.overloaded, f"{feats} n={n}")
                self.assertGreaterEqual(plan.fps, plan.tier.min_fps)

    def test_one_camera_gets_top_quality(self):
        # Tiling is opt-in (native abort on SDK 1.6.0), so the default top tier is `high`.
        plan = CapacityPlanner().plan(_cams(1))
        self.assertEqual(plan.tier.name, "high")
        self.assertEqual(plan.fps, 25)
        self.assertEqual(plan.groups[0].sources[0], "rtsp://cam0/main")
        self.assertEqual(plan.groups[0].network, "upside-yolov8spose")

    def test_one_camera_tiled_when_opted_in(self):
        from src.voyager.capacity_planner import CapacityBudgets

        plan = CapacityPlanner(CapacityBudgets(enable_tiling=True)).plan(_cams(1))
        self.assertEqual(plan.tier.name, "ultra")
        self.assertEqual(plan.fps, 25)
        self.assertTrue(plan.groups[0].sources[0].startswith("tile[size=640,overlap=10]:rtsp://cam0/main"))
        self.assertEqual(plan.groups[0].network, "upside-yolov8spose")

    def test_tracker_profile(self):
        plan = CapacityPlanner().plan(_cams(1), profile="tracker")
        self.assertEqual(plan.tier.name, "tracker")
        self.assertEqual(plan.tier.pose_model, "yolov5m-v7-coco-tracker")
        self.assertEqual(plan.groups[0].network, "yolov5m-v7-coco-tracker")
        self.assertEqual(plan.groups[0].sources[0], "rtsp://cam0/sub")

    def test_tracker_profile_with_pose_feature_upgrades(self):
        plan = CapacityPlanner().plan(_cams(1, frozenset({"pose"})), profile="tracker")
        self.assertNotEqual(plan.tier.name, "tracker")
        self.assertIn(plan.tier.pose_model, ("yolov8npose", "yolov8spose"))

    def test_many_cameras_with_faces_scale_down(self):
        planner = CapacityPlanner()
        plan15 = planner.plan(_cams(15, frozenset({"face"})))
        self.assertGreater(TIER_RANK[plan15.tier.name], TIER_RANK["high"])
        self.assertEqual(plan15.tier.pose_model, "yolov8npose")
        self.assertTrue(all(s.startswith("rtsp://") and "/sub" in s for s in plan15.groups[0].sources))

    def test_decode_budget_forces_sub_stream(self):
        b = CapacityBudgets(decode_mpx_per_s=300)
        plan = CapacityPlanner(b).plan(_cams(6))
        self.assertEqual(plan.tier.stream, "sub")

    def test_groups_by_feature_set(self):
        cams = _cams(3)
        cams[1].features = frozenset({"face"})
        plan = CapacityPlanner().plan(cams)
        names = {g.network: g.camera_ids for g in plan.groups}
        self.assertEqual(len(names), 2)
        self.assertTrue(any(n.endswith("-face") and ids == ["cam_01"] for n, ids in names.items()))

    def test_fixed_profile_and_overload_flag(self):
        planner = CapacityPlanner()
        plan = planner.plan(_cams(2), profile="economy")
        self.assertEqual(plan.tier.name, "economy")
        self.assertLessEqual(plan.fps, 10)
        heavy = planner.plan(_cams(60, frozenset({"face", "lpr"})))
        self.assertTrue(heavy.overloaded)
        self.assertTrue(heavy.reasons)
        with self.assertRaises(ValueError):
            planner.plan(_cams(1), profile="bogus")


class _Obj:
    def __init__(self, sec):
        self._sec = sec

    def get_secondary_meta(self, task):
        return self._sec.get(task)


class TestResultParser(unittest.TestCase):

    def test_geometry(self):
        a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        m = iou_matrix(a, a)
        self.assertAlmostEqual(float(m[0, 0]), 1.0)
        self.assertAlmostEqual(float(m[0, 1]), 0.0)
        persons = np.array([[0, 0, 100, 300], [200, 0, 300, 300]], dtype=np.float32)
        faces = np.array([[40, 10, 60, 40], [240, 200, 260, 230], [500, 0, 510, 10]], dtype=np.float32)
        self.assertEqual(assign_faces_to_persons(faces, persons).tolist(), [0, -1, -1])

        # Test keypoint-guided face weighting: face closer to facial keypoint (nose) associates strongly
        kpts = [
            np.array([[50, 25, 0.9], [45, 20, 0.9], [55, 20, 0.9], [40, 22, 0.9], [60, 22, 0.9]], dtype=np.float32),
            None
        ]
        self.assertEqual(assign_faces_to_persons(faces[:1], persons, person_keypoints=kpts).tolist(), [0])

    def test_parse_full_frame(self):
        emb = np.random.randn(512).astype(np.float32)
        meta = {
            TASK_PERSONS: SimpleNamespace(boxes=np.array([[0, 0, 100, 300], [200, 0, 300, 300]], np.float32),
                                          scores=np.array([0.9, 0.8], np.float32),
                                          keypoints=np.ones((2, 17, 3), np.float32)),
            TASK_TRACKS: SimpleNamespace(boxes={7: [201, 1, 299, 299], 3: [1, 0, 99, 301]}),
            TASK_FACES: SimpleNamespace(boxes=np.array([[40, 10, 60, 40]], np.float32),
                                        scores=np.array([0.95], np.float32),
                                        objects=[_Obj({TASK_FACE_EMB: SimpleNamespace(embedding=[emb.tolist()])})]),
            TASK_PLATES: SimpleNamespace(boxes=np.array([[5, 5, 50, 20]], np.float32), scores=np.array([0.7]),
                                         objects=[_Obj({TASK_PLATE_TEXT: SimpleNamespace(label=" AB123 ")})]),
        }
        img = SimpleNamespace(width=1920, height=1080)
        fa = parse_frame_result(SimpleNamespace(meta=meta, image=img, stream_id=4), 1.0)
        self.assertEqual(fa.stream_id, 4)
        self.assertEqual(fa.frame_size, (1920, 1080))
        self.assertEqual([p["track_id"] for p in fa.persons], [3, 7])
        self.assertEqual(fa.persons[0]["keypoints"].shape, (17, 3))
        self.assertEqual(fa.faces[0]["person_index"], 0)
        np.testing.assert_allclose(fa.faces[0]["embedding"], emb, rtol=1e-6)
        self.assertEqual(fa.plates[0]["plate_text"], "AB123")

    def test_parse_pose_only(self):
        meta = {TASK_PERSONS: SimpleNamespace(boxes=np.zeros((0, 4)), scores=np.zeros(0), keypoints=np.zeros((0, 17, 3)))}
        fa = parse_frame_result(SimpleNamespace(meta=meta, image=None, stream_id=0), 0.0)
        self.assertEqual(fa.persons, [])
        self.assertEqual(fa.faces, [])

    def test_parse_pedestrian_and_vehicle_tracker(self):
        # Native tracker object (matches yolov5m-v7-coco-tracker / upside_remote_cross_line_monitor.py)
        class MockTrack:
            def __init__(self, track_id, class_id, history, score=0.92):
                self.track_id = track_id
                self.class_id = class_id
                self.history = history
                self.score = score

        tracks = [
            MockTrack(101, 0, np.array([[10, 20, 80, 150], [12, 22, 82, 152]])),  # person
            MockTrack(102, 2, np.array([[200, 300, 400, 500]])),  # car (class_id=2, ignored)
            MockTrack(103, 0, np.array([[50, 60, 100, 180]])),  # person
        ]
        res = SimpleNamespace(
            meta={},
            stream_id=1,
            image=SimpleNamespace(width=1280, height=720),
            pedestrian_and_vehicle_tracker=tracks,
        )
        fa = parse_frame_result(res, 2.0)
        self.assertEqual(fa.stream_id, 1)
        self.assertEqual(fa.frame_size, (1280, 720))
        self.assertEqual(len(fa.persons), 2)
        self.assertEqual(fa.persons[0]["track_id"], 101)
        self.assertEqual(fa.persons[0]["bbox"], [12, 22, 82, 152])
        self.assertEqual(fa.persons[0]["confidence"], 0.92)
        self.assertEqual(fa.persons[1]["track_id"], 103)
        self.assertEqual(fa.persons[1]["bbox"], [50, 60, 100, 180])

    def test_parse_keypoints_with_tracker_association(self):
        class MockTrack:
            def __init__(self, track_id, class_id, history, score=0.9):
                self.track_id = track_id
                self.class_id = class_id
                self.history = history
                self.score = score

        tracks = [
            MockTrack(10, 0, np.array([[10, 10, 100, 200]])),
        ]
        # Keypoints detected for the person at [10, 10, 100, 200]
        kpts = np.full((1, 17, 3), 42.0, dtype=np.float32)
        meta = {
            "keypoint_detections": SimpleNamespace(
                boxes=np.array([[10, 10, 100, 200]], dtype=np.float32),
                scores=np.array([0.95], dtype=np.float32),
                keypoints=kpts,
            )
        }
        res = SimpleNamespace(
            meta=meta,
            stream_id=0,
            image=None,
            pedestrian_and_vehicle_tracker=tracks,
        )
        fa = parse_frame_result(res, 1.0)
        self.assertEqual(len(fa.persons), 1)
        self.assertEqual(fa.persons[0]["track_id"], 10)
        self.assertIsNotNone(fa.persons[0]["keypoints"])
        self.assertEqual(fa.persons[0]["keypoints"].shape, (17, 3))
        self.assertEqual(fa.persons[0]["keypoints"][0, 0], 42.0)

    def test_parse_keypoints_from_various_meta_formats(self):
        # 2D (17, 2) keypoints without confidence -> auto adds 1.0 confidence column
        kpts_2d = np.ones((1, 17, 2), dtype=np.float32) * 15.0
        meta = {
            "pose": SimpleNamespace(
                boxes=np.array([[5, 5, 50, 100]], dtype=np.float32),
                scores=np.array([0.88], dtype=np.float32),
                keypoints=kpts_2d,
            )
        }
        res = SimpleNamespace(meta=meta, image=None, stream_id=0)
        fa = parse_frame_result(res, 1.0)
        self.assertEqual(len(fa.persons), 1)
        self.assertEqual(fa.persons[0]["keypoints"].shape, (17, 3))
        self.assertEqual(fa.persons[0]["keypoints"][0, 2], 1.0)


class TestFaceDatabase(unittest.TestCase):

    def test_enroll_match_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = FaceDatabase(db_path=os.path.join(tmp, "db.json"))
            john = np.random.randn(512).astype(np.float32)
            jane = np.random.randn(512).astype(np.float32)
            db.add_identity("John", john)
            db.add_identity("Jane", jane)
            res = db.match_batch(np.stack([john, jane, np.random.randn(512)]), threshold=0.9)
            self.assertEqual([r[0] for r in res], ["John", "Jane", "Unknown"])
            self.assertEqual(db.match(john, 0.5)[0], "John")
            db2 = FaceDatabase(db_path=os.path.join(tmp, "db.json"))
            self.assertEqual(sorted(db2.list_identities()), ["Jane", "John"])
            self.assertTrue(db2.remove_identity("Jane"))

    def test_legacy_file_is_backed_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.json")
            import json
            with open(path, "w") as f:
                json.dump({"Old": [0.1] * 512}, f)  # legacy v1 flat format
            db = FaceDatabase(db_path=path)
            self.assertEqual(db.list_identities(), [])
            self.assertTrue(os.path.exists(os.path.join(tmp, "db.legacy.json")))

    def test_multi_template_gallery_and_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "faces.json")
            db = FaceDatabase(db_path=db_path)

            v_front = np.zeros(512, dtype=np.float32)
            v_front[0] = 1.0
            v_profile = np.zeros(512, dtype=np.float32)
            v_profile[1] = 1.0

            db.add_identity("Alice", v_front, thumbnail="data:image/jpeg;base64,alice1")
            db.add_identity("Alice", v_profile)

            prof = db.get_profile("Alice")
            self.assertIsNotNone(prof)
            self.assertEqual(prof["sample_count"], 2)
            self.assertEqual(prof["thumbnail"], "data:image/jpeg;base64,alice1")

            # Match matches both frontal and side profile
            m_p, s_p = db.match(v_profile, threshold=0.8)
            self.assertEqual(m_p, "Alice")
            self.assertGreaterEqual(s_p, 0.99)

            m_f, s_f = db.match(v_front, threshold=0.8)
            self.assertEqual(m_f, "Alice")
            self.assertGreaterEqual(s_f, 0.99)

            # Persists across reload
            db2 = FaceDatabase(db_path=db_path)
            prof2 = db2.get_profile("Alice")
            self.assertEqual(prof2["sample_count"], 2)
            self.assertEqual(prof2["thumbnail"], "data:image/jpeg;base64,alice1")
            self.assertEqual(len(db2.get_profiles()), 1)

    def test_ambiguity_margin_prevents_false_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = FaceDatabase(db_path=os.path.join(tmp, "db.json"))
            v_alice = np.zeros(512, dtype=np.float32)
            v_alice[0] = 1.0
            v_bob = np.zeros(512, dtype=np.float32)
            v_bob[1] = 1.0

            db.add_identity("Alice", v_alice)
            db.add_identity("Bob", v_bob)

            # Query vector that is nearly equally similar to Alice and Bob
            q = np.zeros(512, dtype=np.float32)
            q[0] = 0.71
            q[1] = 0.70
            q = q / np.linalg.norm(q)

            # Without margin (ambiguity_margin=0.0): Alice would barely win
            res_no_margin = db.match(q, threshold=0.5, ambiguity_margin=0.0)
            self.assertEqual(res_no_margin[0], "Alice")

            # With margin (ambiguity_margin=0.03): candidate gap is < 0.03 -> safely rejected as Unknown
            res_with_margin = db.match(q, threshold=0.5, ambiguity_margin=0.03)
            self.assertEqual(res_with_margin[0], "Unknown")

    def test_cpu_face_embedder(self):
        from src.utils.face_embedder_cpu import InceptionResnetV1, get_cpu_face_embedder
        import torch

        # Test forward pass with synthetic tensor
        m = InceptionResnetV1()
        m.eval()
        t = torch.randn(1, 3, 160, 160)
        with torch.no_grad():
            out = m(t)
        self.assertEqual(out.shape, (1, 512))

        # Test embedding method with synthetic image
        embedder = get_cpu_face_embedder()
        self.assertIsNotNone(embedder)
        img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        emb = embedder.embed(img)
        if emb is not None:
            self.assertEqual(emb.shape, (512,))
            self.assertAlmostEqual(float(np.linalg.norm(emb)), 1.0, places=4)


class TestIdentityResolver(unittest.TestCase):

    def test_votes_stabilise(self):
        r = TrackIdentityResolver()
        name = None
        for _ in range(3):
            name, _ = r.update("c", 1, "Alice", 0.8, now=1.0)
        self.assertEqual(name, "Alice")
        name, _ = r.update("c", 1, "Bob", 0.6, now=1.1)  # single outlier doesn't flip identity
        self.assertEqual(name, "Alice")
        r.purge("c", [], now=100.0)
        self.assertIsNone(r.get("c", 1))


class TestPipelineSimulated(unittest.TestCase):

    def _wait(self, cond, timeout=5.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if cond():
                return True
            time.sleep(0.05)
        return False

    def test_pipeline_runs_and_replans(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = MultiCameraPipeline(_sim_config(tmp, 2), simulate=True)
            p.start()
            try:
                self.assertEqual(p.runtime.backend, "simulation")
                self.assertTrue(self._wait(lambda: p.get_stats()["persons"] > 0))
                self.assertEqual(p.plan.groups[0].network, "upside-yolov8spose-face")
                cams = p.get_camera_status()
                self.assertEqual(len(cams), 2)
                self.assertTrue(self._wait(lambda: all(c["state"] == "live" for c in p.get_camera_status())))

                # Disabling face recognition changes the network composition
                p.set_model_enabled("face_recognizer", False)
                p.replan_now()
                self.assertTrue(all(not g.spec.face for g in p.plan.groups))

                # Per-camera override splits cameras into feature groups
                p.set_model_enabled("face_recognizer", True, "cam_01")
                p.replan_now()
                self.assertEqual(len(p.plan.groups), 2)

                # Adding cameras re-plans to a lower tier
                for i in range(2, 12):
                    p.add_camera({"id": f"cam_{i:02d}", "source": f"rtsp://cam{i}/main",
                                  "source_sub": f"rtsp://cam{i}/sub"})
                p.set_model_enabled("face_recognizer", True)
                p.replan_now()
                self.assertGreater(TIER_RANK[p.plan.tier.name], TIER_RANK["ultra"])
                self.assertTrue(p.remove_camera("cam_11"))
                self.assertEqual(len(p.get_camera_status()), 11)
            finally:
                p.stop()

    def test_live_enrollment_and_recognition(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _sim_config(tmp, 1)
            p = MultiCameraPipeline(cfg, simulate=True)
            p.start()
            try:
                self.assertTrue(self._wait(lambda: p._latest.get("cam_00", {}).get("faces")))
                ok, msg = p.enroll_identity("Alice", cam_id="cam_00")
                self.assertTrue(ok, msg)
                self.assertTrue(self._wait(lambda: p.get_stats()["faces_recognized"] >= 1))
            finally:
                p.stop()

    def test_cpu_face_embedding_fallback_when_aipu_embedding_absent(self):
        from unittest.mock import MagicMock, patch
        from src.voyager.result_parser import FrameAnalysis

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _sim_config(tmp, 1)
            p = MultiCameraPipeline(cfg, simulate=True)

            # Enroll a test face into face_db
            dummy_emb = np.ones(512, dtype=np.float32)
            dummy_emb = dummy_emb / np.linalg.norm(dummy_emb)
            p.face_db.add_identity("TestSubject", [dummy_emb])

            # Prepare a FrameAnalysis where face embedding is None (omitted on 4-core multi-model pipeline)
            fa = FrameAnalysis(
                stream_id=0,
                timestamp=time.time(),
                persons=[{"track_id": 1, "bbox": [100, 100, 300, 500], "confidence": 0.9}],
                faces=[{"bbox": [120, 110, 200, 200], "confidence": 0.95, "embedding": None, "person_index": 0}],
                plates=[],
            )
            dummy_img = np.zeros((720, 1280, 3), dtype=np.uint8)

            mock_embedder = MagicMock()
            mock_embedder.embed_crop.return_value = dummy_emb

            with patch("src.utils.face_embedder_cpu.get_cpu_face_embedder", return_value=mock_embedder):
                p._on_result("cam_00", fa, lambda: dummy_img)

            # Face embedding was computed on CPU and identity was matched
            self.assertIsNotNone(fa.faces[0]["embedding"])
            self.assertTrue(np.allclose(fa.faces[0]["embedding"], dummy_emb))
            latest_faces = p._latest.get("cam_00", {}).get("faces", [])
            self.assertEqual(len(latest_faces), 1)
            self.assertEqual(latest_faces[0]["name"], "TestSubject")

    def test_preview_only_renders_when_viewed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = MultiCameraPipeline(_sim_config(tmp, 2), simulate=True)
            p.start()
            try:
                time.sleep(0.5)
                self.assertIsNone(p.preview.latest("cam_00"))
                p.preview.acquire("cam_00")
                item = p.preview.wait_next("cam_00", -1, timeout=5)
                self.assertIsNotNone(item)
                self.assertTrue(item[1][:2] == b"\xff\xd8")  # JPEG SOI
                p.preview.release("cam_00")
                self.assertIsNotNone(p.preview.snapshot("grid", timeout=5))
            finally:
                p.stop()

    def test_visualizer(self):
        vis = Visualizer({})
        frame = np.zeros((360, 640, 3), np.uint8)
        out = vis.draw_frame(frame, detections=[{"bbox": [10, 10, 100, 200], "confidence": 0.9, "track_id": 1}],
                             poses=[{"keypoints": np.full((17, 3), 50.0)}],
                             faces=[{"bbox": [20, 20, 60, 60], "name": "Alice", "similarity": 0.8}],
                             stream_title="t", fps=10.0)
        self.assertEqual(out.shape, frame.shape)
        self.assertGreater(int(out.sum()), 0)

    def test_visualizer_normalized_and_pixel_keypoints(self):
        vis = Visualizer({})
        frame = np.zeros((360, 640, 3), np.uint8)
        # Normalized keypoints in [0.0, 1.0]
        kpts_norm = np.array([
            [0.5, 0.1, 0.9], [0.4, 0.15, 0.9], [0.6, 0.15, 0.9],
            [0.3, 0.2, 0.9], [0.7, 0.2, 0.9], [0.4, 0.3, 0.9],
            [0.6, 0.3, 0.9], [0.35, 0.4, 0.9], [0.65, 0.4, 0.9],
            [0.3, 0.5, 0.9], [0.7, 0.5, 0.9], [0.45, 0.6, 0.9],
            [0.55, 0.6, 0.9], [0.45, 0.75, 0.9], [0.55, 0.75, 0.9],
            [0.45, 0.9, 0.9], [0.55, 0.9, 0.9],
        ], dtype=np.float32)
        out = vis.draw_frame(frame, detections=[], poses=[{"keypoints": kpts_norm}],
                             faces=[], stream_title="test", fps=15.0)
        self.assertEqual(out.shape, frame.shape)
        self.assertGreater(int(out.sum()), 0)

    def test_compose_grid_aspect_ratio(self):
        from src.render.preview import PreviewHub
        hub = PreviewHub(lambda f, p: f, grid_size=(1280, 720))
        try:
            # 2 cameras, 16:9 frames (640x360)
            f1 = np.zeros((360, 640, 3), dtype=np.uint8)
            f2 = np.zeros((360, 640, 3), dtype=np.uint8)
            hub._tiles = {"cam1": f1, "cam2": f2}
            grid = hub.compose_grid()
            # 2 cameras side by side: each tile is 640x360 -> total size 1280x360 (16:9 each)
            self.assertEqual(grid.shape[1], 1280)
            self.assertEqual(grid.shape[0], 360)
            self.assertAlmostEqual((grid.shape[1] / 2) / grid.shape[0], 16.0 / 9.0, places=2)
        finally:
            hub.stop()

    def test_derive_head_bbox(self):
        # Invalid bounding boxes return None
        self.assertIsNone(MultiCameraPipeline._derive_head_bbox({}, 1920, 1080))
        self.assertIsNone(MultiCameraPipeline._derive_head_bbox({"bbox": [0, 0, 0, 0]}, 1920, 1080))
        self.assertIsNone(MultiCameraPipeline._derive_head_bbox({"bbox": [100, 100, 50, 50]}, 1920, 1080))

        # Anatomical prior fallback when keypoints are missing
        person = {"bbox": [100, 100, 300, 500]}
        box = MultiCameraPipeline._derive_head_bbox(person, 1920, 1080)
        self.assertIsNotNone(box)
        self.assertEqual(len(box), 4)
        self.assertGreaterEqual(box[0], 0)
        self.assertLessEqual(box[2], 1920)
        self.assertAlmostEqual(box[1], 100.0) # starts near top of person

        # Keypoint-derived head box around facial landmarks (COCO 0..4)
        kpts = np.zeros((17, 3), dtype=np.float32)
        kpts[0] = [200, 150, 0.9] # nose
        kpts[1] = [190, 140, 0.9] # left eye
        kpts[2] = [210, 140, 0.9] # right eye
        kpts[3] = [180, 145, 0.9] # left ear
        kpts[4] = [220, 145, 0.9] # right ear
        person_with_kpts = {"bbox": [100, 100, 300, 500], "keypoints": kpts}
        head_box = MultiCameraPipeline._derive_head_bbox(person_with_kpts, 1920, 1080)
        self.assertIsNotNone(head_box)
        # Face bounding box contains the nose and eyes
        self.assertLessEqual(head_box[0], 190)
        self.assertGreaterEqual(head_box[2], 210)
        self.assertLessEqual(head_box[1], 140)
        self.assertGreaterEqual(head_box[3], 150)


class TestWebApi(unittest.TestCase):

    def test_api_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "config.yaml")
            cfg = _sim_config(tmp, 2)
            with open(cfg_path, "w") as f:
                yaml.safe_dump(cfg, f)
            p = MultiCameraPipeline(cfg, simulate=True, config_path=cfg_path)
            p.start()
            srv = WebServer(p, host="127.0.0.1", port=0, use_https=False)
            try:
                for method, path, body in [("GET", "/api/status", {}), ("GET", "/api/models", {}),
                                           ("GET", "/api/capacity", {}), ("GET", "/api/cameras", {})]:
                    status, payload = srv.handle_api(method, path, {}, body)
                    self.assertEqual(status, 200, path)
                st = srv.handle_api("GET", "/api/status", {}, {})[1]
                self.assertEqual(st["backend"], "simulation")
                self.assertIn("aipu", st["telemetry"])
                self.assertEqual(len(st["models"]), 5)

                status, payload = srv.handle_api("POST", "/api/models/toggle", {},
                                                 {"model_id": "human_detector", "enabled": False})
                self.assertEqual(status, 200)
                self.assertFalse(p.is_model_enabled("human_detector"))
                self.assertEqual(srv.handle_api("POST", "/api/models/toggle", {}, {"model_id": "nope"})[0], 400)

                status, payload = srv.handle_api("POST", "/api/capacity/profile", {}, {"profile": "economy"})
                self.assertEqual(payload["profile"], "economy")
                # legacy dashboard profile names still work
                status, payload = srv.handle_api("POST", "/api/models/configure_detector", {},
                                                 {"profile": "high_precision", "detect_interval": 2})
                self.assertEqual(payload["profile"], "high")

                status, payload = srv.handle_api("POST", "/api/cameras", {}, {"id": "cam_x", "source": "rtsp://x"})
                self.assertEqual(status, 200)
                with open(cfg_path) as f:
                    self.assertIn("cam_x", [c["id"] for c in yaml.safe_load(f)["cameras"]])
                self.assertEqual(srv.handle_api("POST", "/api/cameras", {}, {"id": "cam_x", "source": "rtsp://x"})[0], 400)
                self.assertEqual(srv.handle_api("DELETE", "/api/cameras/cam_x", {}, {})[0], 200)

                status, payload = srv.handle_api("POST", "/api/enroll_face", {}, {"name": "Bob"})
                self.assertEqual(status, 400)
                img = np.random.randint(0, 255, (120, 120, 3), np.uint8)

                # Test enrolling via image even when face_recognizer is disabled
                p.set_model_enabled("face_recognizer", False)
                status, payload = srv.handle_api("POST", "/api/enroll_face", {}, {"name": "Bob", "_image": img})
                self.assertEqual(status, 200, payload)
                self.assertIn("Bob", srv.handle_api("GET", "/api/identities", {}, {})[1]["identities"])

                # Test use_live_frame requires face_recognizer to be on
                status, payload = srv.handle_api("POST", "/api/enroll_face", {}, {"name": "Charlie", "use_live_frame": True})
                self.assertEqual(status, 400)
                self.assertIn("Face recognition must be enabled", payload.get("error", ""))

                # Re-enable face_recognizer and test live frame enrollment
                p.set_model_enabled("face_recognizer", True)
                with p._state_lock:
                    p._latest.setdefault("cam_00", {})
                    p._latest["cam_00"].update({
                        "persons": 1, "faces_detected": 1, "known_faces": 0, "plates": 0,
                        "faces": [{"bbox": [10, 10, 100, 100], "name": "Unknown", "embedding": np.ones(512)}]
                    })
                status, payload = srv.handle_api("POST", "/api/enroll_face", {}, {"name": "Charlie", "use_live_frame": True, "camera_id": "cam_00"})
                self.assertEqual(status, 200, payload)
                self.assertIn("Charlie", srv.handle_api("GET", "/api/identities", {}, {})[1]["identities"])

                # display & system info endpoints
                status, disp = srv.handle_api("GET", "/api/display", {}, {})
                self.assertEqual(status, 200)
                self.assertIn("draw_boxes", disp)
                status, disp_post = srv.handle_api("POST", "/api/display", {}, {"draw_boxes": False})
                self.assertEqual(status, 200)
                self.assertFalse(disp_post["config"]["draw_boxes"])

                # face config tuning endpoints
                status, face_cfg = srv.handle_api("GET", "/api/models/face_config", {}, {})
                self.assertEqual(status, 200)
                self.assertIn("match_threshold", face_cfg)
                self.assertIn("ambiguity_margin", face_cfg)
                self.assertIn("keypoint_guided", face_cfg)

                status, face_cfg_post = srv.handle_api("POST", "/api/models/face_config", {}, {
                    "match_threshold": 0.58,
                    "ambiguity_margin": 0.05,
                    "face_conf": 0.70,
                    "min_face_px": 64,
                    "require_person_body": True,
                    "keypoint_guided": False,
                })
                self.assertEqual(status, 200)
                self.assertEqual(face_cfg_post["config"]["match_threshold"], 0.58)
                self.assertEqual(face_cfg_post["config"]["ambiguity_margin"], 0.05)
                self.assertFalse(face_cfg_post["config"]["keypoint_guided"])
                self.assertFalse(p.keypoint_guided)

                # Re-enable keypoint_guided
                status, face_cfg_post2 = srv.handle_api("POST", "/api/models/face_config", {}, {
                    "keypoint_guided": True,
                })
                self.assertEqual(status, 200)
                self.assertTrue(p.keypoint_guided)
                self.assertEqual(p.match_threshold, 0.58)

                status, sys_info = srv.handle_api("GET", "/api/system_info", {}, {})
                self.assertEqual(status, 200)
                self.assertEqual(sys_info["host"]["product_name"], "Upside AI Box")

                # logs endpoints
                status, logs_list = srv.handle_api("GET", "/api/logs/list", {}, {})
                self.assertEqual(status, 200)
                self.assertIn("logs", logs_list)
                self.assertIn("retention_days", logs_list)

                status, logs_view = srv.handle_api("GET", "/api/logs/view", {"filename": logs_list.get("current")}, {})
                self.assertEqual(status, 200)
                self.assertIn("content", logs_view)

                if srv.app:
                    client = srv.app.test_client()
                    self.assertEqual(client.get("/").status_code, 200)
                    self.assertEqual(client.get("/settings").status_code, 200)
                    self.assertEqual(client.get("/api/status").status_code, 200)
                    self.assertEqual(client.get("/api/logs/list").status_code, 200)
                    self.assertEqual(client.get("/api/logs/download").status_code, 200)
                    self.assertEqual(client.post("/api/models/toggle",
                                                 json={"model_id": "pose_estimator", "enabled": False}).status_code, 200)
                    self.assertFalse(p.is_model_enabled("pose_estimator"))
                    self.assertEqual(client.get("/api/nope").status_code, 404)
            finally:
                p.stop()

    def test_auto_updater_and_web_api(self):
        """Tests AutoUpdater configuration, intervals, git check mocks, and WebServer update endpoints."""
        from unittest.mock import patch
        from src.utils.auto_updater import AutoUpdater, CHECK_INTERVALS_SEC

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg_path = os.path.join(tmpdir, "test_config.yaml")
            initial_cfg = _sim_config(tmpdir, 0)
            initial_cfg["auto_update"] = {"enabled": True, "branch": "live", "check_interval": "daily",
                                          "install_time": "immediately", "remote": "origin"}
            with open(tmp_cfg_path, "w") as f:
                yaml.safe_dump(initial_cfg, f)

            updater = AutoUpdater(initial_cfg, config_path=tmp_cfg_path, restart_callback=lambda: None)
            self.assertTrue(updater.enabled)
            self.assertEqual(CHECK_INTERVALS_SEC["daily"], 86400)
            updater.update_config({"enabled": False, "check_interval": "weekly", "install_time": "03:00",
                                   "branch": "release-v1"})
            with open(tmp_cfg_path, "r") as f:
                saved_yaml = yaml.safe_load(f)
            self.assertFalse(saved_yaml["auto_update"]["enabled"])
            self.assertEqual(saved_yaml["auto_update"]["check_interval"], "weekly")

            pipeline = MultiCameraPipeline(initial_cfg, simulate=True)
            web_server = WebServer(pipeline, auto_updater=updater, host="127.0.0.1", port=8000, use_https=False)
            status, data = web_server.handle_api("GET", "/api/update/status", {}, {})
            self.assertEqual(data["branch"], "release-v1")
            web_server.handle_api("POST", "/api/update/config", {}, {"enabled": True, "check_interval": "hourly"})
            self.assertTrue(updater.enabled)
            with patch.object(updater, "check_for_updates", return_value={"success": True}):
                self.assertTrue(web_server.handle_api("POST", "/api/update/check", {}, {})[1]["success"])
            with patch.object(updater, "apply_update_and_restart", return_value={"success": True}):
                self.assertTrue(web_server.handle_api("POST", "/api/update/install", {}, {})[1]["success"])
            updater.stop()
            pipeline.preview.stop()

    def test_camera_discovery_and_test_connection(self):
        """Tests ONVIF/RTSP discovery utilities, URL builder, connection testing, and WebServer discovery endpoints."""
        from unittest.mock import patch, MagicMock
        from src.utils.camera_discovery import (
            build_rtsp_url,
            get_default_subnet,
            test_camera_stream,
            discover_network_cameras,
        )

        # 1. Test build_rtsp_url formatting
        url1 = build_rtsp_url("192.168.1.50:554/live/ch0", "admin", "pass123")
        self.assertEqual(url1, "rtsp://admin:pass123@192.168.1.50:554/live/ch0")

        url2 = build_rtsp_url("rtsp://10.0.0.99:8554/stream1", None, None)
        self.assertEqual(url2, "rtsp://10.0.0.99:8554/stream1")

        # 2. Test get_default_subnet returns valid string
        sub = get_default_subnet()
        self.assertIsInstance(sub, str)
        self.assertTrue("/24" in sub or "/16" in sub)

        # 3. Test test_camera_stream success with mock cv2.VideoCapture
        mock_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, mock_frame)
        mock_cap.get.side_effect = lambda prop: 1280.0 if prop == 3 else (720.0 if prop == 4 else 25.0)

        with patch("cv2.VideoCapture", return_value=mock_cap):
            res = test_camera_stream("rtsp://192.168.1.50:554/h264Preview_01_main", "admin", "admin", timeout_s=1.0)
            self.assertTrue(res["success"])
            self.assertEqual((res["width"], res["height"]), (1280, 720))
            self.assertEqual(res["fps"], 25.0)
            self.assertTrue(res["preview_image"].startswith("data:image/jpeg;base64,"))
            self.assertGreaterEqual(res["latency_ms"], 0)

        # 4. Test test_camera_stream failure
        mock_cap_fail = MagicMock()
        mock_cap_fail.isOpened.return_value = False
        with patch("cv2.VideoCapture", return_value=mock_cap_fail):
            res_fail = test_camera_stream("rtsp://invalid-camera", timeout_s=0.5)
            self.assertFalse(res_fail["success"])
            self.assertIn("error", res_fail)

        # 5. Test WebServer API endpoints
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg_path = os.path.join(tmpdir, "config.yaml")
            cfg = _sim_config(tmpdir, 1)
            with open(tmp_cfg_path, "w") as f:
                yaml.safe_dump(cfg, f)
            pipeline = MultiCameraPipeline(cfg, simulate=True, config_path=tmp_cfg_path)
            web_server = WebServer(pipeline, host="127.0.0.1", port=0, use_https=False)
            try:
                # GET /api/cameras/discover
                mock_discovered = {
                    "success": True,
                    "subnet": "192.168.1.0/24",
                    "count": 1,
                    "cameras": [{
                        "ip": "192.168.1.100",
                        "port": 554,
                        "service": "ONVIF/RTSP",
                        "manufacturer": "Hikvision",
                        "model": "DS-2CD",
                        "suggested_stream": "rtsp://192.168.1.100:554/Streaming/Channels/101",
                        "already_added": False,
                    }]
                }
                with patch("src.utils.camera_discovery.discover_network_cameras", return_value=mock_discovered):
                    code, body = web_server.handle_api("GET", "/api/cameras/discover", {}, {})
                    self.assertEqual(code, 200)
                    self.assertTrue(body["success"])
                    self.assertEqual(len(body["cameras"]), 1)
                    self.assertEqual(body["cameras"][0]["ip"], "192.168.1.100")

                    # POST /api/cameras/discover with specific subnet
                    code, body = web_server.handle_api("POST", "/api/cameras/discover", {}, {"subnet": "192.168.1.0/24"})
                    self.assertEqual(code, 200)
                    self.assertTrue(body["success"])

                # POST /api/cameras/test-connection without rtsp_url
                code, body = web_server.handle_api("POST", "/api/cameras/test-connection", {}, {})
                self.assertEqual(code, 400)
                self.assertIn("required", body["error"])

                # POST /api/cameras/test-connection with mock
                with patch("src.utils.camera_discovery.test_camera_stream", return_value={"success": True, "width": 1920, "height": 1080, "fps": 30.0, "latency_ms": 42.0}):
                    code, body = web_server.handle_api("POST", "/api/cameras/test-connection", {}, {"rtsp_url": "rtsp://test/main"})
                    self.assertEqual(code, 200)
                    self.assertTrue(body["success"])
                    self.assertEqual((body["width"], body["height"]), (1920, 1080))

                # Test Flask routes if app is present
                if web_server.app:
                    client = web_server.app.test_client()
                    with patch("src.utils.camera_discovery.discover_network_cameras", return_value=mock_discovered):
                        resp = client.get("/api/cameras/discover")
                        self.assertEqual(resp.status_code, 200)
                        self.assertTrue(resp.get_json()["success"])

                    with patch("src.utils.camera_discovery.test_camera_stream", return_value={"success": True, "width": 1280, "height": 720}):
                        resp = client.post("/api/cameras/test-connection", json={"rtsp_url": "rtsp://test"})
                        self.assertEqual(resp.status_code, 200)
                        self.assertTrue(resp.get_json()["success"])

                # 6. Test tools/discover_cameras.py CLI main
                from tools.discover_cameras import main as discover_cli_main
                with patch("sys.argv", ["discover_cameras.py", "--subnet", "127.0.0.0/30", "--json"]):
                    with patch("src.utils.camera_discovery.discover_network_cameras", return_value={"success": True, "count": 1, "cameras": [{"ip": "127.0.0.1", "port": 554, "vendor": "TestCam"}]}):
                        exit_code = discover_cli_main()
                        self.assertEqual(exit_code, 0)
            finally:
                pipeline.stop()

    def test_multi_channel_dvr_probing_and_batch_linking(self):
        """Tests probe_device_channels, add_cameras_batch, and multi-channel API endpoints."""
        from unittest.mock import patch
        from src.utils.camera_discovery import probe_device_channels, DVR_NVR_PRESETS

        # 1. Test probe_device_channels with simulated responses
        def _mock_test_stream(url, username=None, password=None, timeout_s=3.5, transport="auto"):
            # Mock channels 1, 2, 3 as active, others as inactive
            ch_match = None
            for num in range(1, 17):
                if f"{num}02" in url or f"channel={num}" in url or f"c{num}" in url:
                    ch_match = num
                    break
            if ch_match is not None and ch_match <= 3:
                return {
                    "success": True,
                    "url": url,
                    "raw_url": url,
                    "width": 1920,
                    "height": 1080,
                    "fps": 15.0,
                    "latency_ms": 35.0,
                    "transport": transport,
                    "preview_image": "data:image/jpeg;base64,fakejpgdata",
                }
            return {
                "success": False,
                "url": url,
                "error": "No signal on channel",
            }

        with patch("src.utils.camera_discovery.test_camera_stream", side_effect=_mock_test_stream):
            # Test Hikvision DVR preset probing (8 channels)
            res = probe_device_channels(
                ip="192.168.1.200",
                port=554,
                username="admin",
                password="password123",
                vendor="Hikvision",
                max_channels=8,
            )
            self.assertTrue(res["success"])
            self.assertEqual(res["total_probed"], 8)
            self.assertEqual(res["online_count"], 3)
            self.assertEqual(len(res["channels"]), 8)
            # Verify sorted order
            self.assertEqual([c["channel"] for c in res["channels"]], list(range(1, 9)))
            # Check online channels
            self.assertTrue(res["channels"][0]["online"])
            self.assertEqual(res["channels"][0]["width"], 1920)
            self.assertFalse(res["channels"][4]["online"])

            # Test Dahua DVR preset probing
            res_dahua = probe_device_channels(
                ip="192.168.1.201",
                vendor="Dahua",
                max_channels=4,
            )
            self.assertTrue(res_dahua["success"])
            self.assertEqual(res_dahua["total_probed"], 4)
            self.assertIn("cam/realmonitor", res_dahua["pattern"])

        # 2. Test MultiCameraPipeline add_cameras_batch
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg_path = os.path.join(tmpdir, "config.yaml")
            cfg = _sim_config(tmpdir, 1)
            with open(tmp_cfg_path, "w") as f:
                yaml.safe_dump(cfg, f)
            pipeline = MultiCameraPipeline(cfg, simulate=True, config_path=tmp_cfg_path)
            web_server = WebServer(pipeline, host="127.0.0.1", port=0, use_https=False)
            try:
                initial_count = len(pipeline.config.get("cameras", []))
                batch_cams = [
                    {"name": "DVR CH 1", "source": "rtsp://admin:pass@192.168.1.200:554/Streaming/Channels/102", "native_fps": 15},
                    {"name": "DVR CH 2", "source": "rtsp://admin:pass@192.168.1.200:554/Streaming/Channels/202", "native_fps": 15},
                    {"name": "DVR CH 3", "source": "rtsp://admin:pass@192.168.1.200:554/Streaming/Channels/302", "native_fps": 15},
                ]
                added = pipeline.add_cameras_batch(batch_cams)
                self.assertEqual(len(added), 3)
                self.assertEqual(len(pipeline.config["cameras"]), initial_count + 3)
                # Verify unique auto-generated IDs
                ids = [c["id"] for c in added]
                self.assertEqual(len(set(ids)), 3)
                self.assertTrue(all(cid.startswith("cam_") for cid in ids))

                # Verify persisting to YAML disk
                with open(tmp_cfg_path, "r") as f:
                    disk_cfg = yaml.safe_load(f)
                self.assertEqual(len(disk_cfg["cameras"]), initial_count + 3)

                # 3. Test WebServer /api/cameras/test-channels endpoint
                mock_probe_res = {
                    "success": True,
                    "ip": "192.168.1.200",
                    "total_probed": 4,
                    "online_count": 2,
                    "channels": [
                        {"channel": 1, "online": True, "source": "rtsp://.../102"},
                        {"channel": 2, "online": True, "source": "rtsp://.../202"},
                    ],
                }
                with patch("src.utils.camera_discovery.probe_device_channels", return_value=mock_probe_res):
                    code, body = web_server.handle_api("POST", "/api/cameras/test-channels", {}, {"ip": "192.168.1.200", "channel_count": 4})
                    self.assertEqual(code, 200)
                    self.assertTrue(body["success"])
                    self.assertEqual(body["online_count"], 2)

                # Test missing IP
                code, body = web_server.handle_api("POST", "/api/cameras/test-channels", {}, {})
                self.assertEqual(code, 400)
                self.assertIn("required", body["error"])

                # 4. Test WebServer /api/cameras/batch endpoint
                batch_req = {
                    "cameras": [
                        {"name": "Batch Cam 1", "source": "rtsp://192.168.1.50/live/1"},
                        {"name": "Batch Cam 2", "source": "rtsp://192.168.1.50/live/2"},
                    ]
                }
                code, body = web_server.handle_api("POST", "/api/cameras/batch", {}, batch_req)
                self.assertEqual(code, 200)
                self.assertTrue(body["success"])
                self.assertEqual(body["count"], 2)

                # Test invalid batch request (empty)
                code, body = web_server.handle_api("POST", "/api/cameras/batch", {}, {"cameras": []})
                self.assertEqual(code, 400)
                self.assertIn("required", body["error"])
            finally:
                pipeline.stop()

    def test_voyager_runtime_pipeline_kwargs(self):
        """Verifies that VoyagerRuntime defaults specified_frame_rate to 0 to prevent videorate duplication."""
        from unittest.mock import patch
        from src.voyager.stream_runtime import VoyagerRuntime
        from src.voyager.capacity_planner import CapacityPlan, TIERS

        with patch("src.voyager.sdk.sdk_modules", return_value=SimpleNamespace()):
            runtime = VoyagerRuntime({"low_latency": False, "aipu_cores": 4, "rtsp_latency_ms": 200},
                                     lambda r: None, lambda *a: None)
            dummy_plan = SimpleNamespace(fps=25)
            kwargs = runtime._pipeline_kwargs(dummy_plan)
            self.assertEqual(kwargs["specified_frame_rate"], 0)
            self.assertFalse(kwargs["low_latency"])
            self.assertEqual(kwargs["aipu_cores"], 4)

            # Explicit override
            runtime_custom = VoyagerRuntime({"specified_frame_rate": 15}, lambda r: None, lambda *a: None)
            self.assertEqual(runtime_custom._pipeline_kwargs(dummy_plan)["specified_frame_rate"], 15)

    def test_diag_hw_decode_helpers(self):
        """Verifies hardware video decoding diagnostic helper functions execute reliably."""
        from tools.diag_hw_decode import (
            calculate_cpu_percent,
            check_config_yaml,
            check_hardware_nodes,
            check_system,
        )

        check_system()
        nodes = check_hardware_nodes()
        self.assertIn("/dev/mpp_service", nodes)
        self.assertIn("/dev/rga", nodes)

        pct = calculate_cpu_percent((100.0, 50.0), (200.0, 75.0))
        self.assertAlmostEqual(pct, 75.0)

        # calculate_cpu_percent with zero delta
        self.assertEqual(calculate_cpu_percent((100.0, 50.0), (100.0, 50.0)), 0.0)

        # check_config_yaml reads camera stream
        cam_url = check_config_yaml()
        self.assertTrue(cam_url is None or cam_url.startswith("rtsp://"))

    def test_daily_rolling_logger_and_retention(self):
        """Verifies daily rolling logger creation, record capture, line reading, and 30-day retention pruning."""
        from src.utils.logger import DailyRollingLogger
        import datetime

        with tempfile.TemporaryDirectory() as tmp_log_dir:
            logger = DailyRollingLogger(log_dir=tmp_log_dir, max_retention_days=30, capture_stdout=False)
            logger.write_record("Line 1: System started.\n")
            logger.write_record("Line 2: Metis AIPU online.\n")

            logs = logger.list_logs()
            self.assertEqual(len(logs), 1)
            self.assertTrue(logs[0]["is_current"])

            # Read log
            res = logger.read_log(logs[0]["filename"], tail=10)
            self.assertIn("Metis AIPU online", res["content"])
            self.assertEqual(res["total_lines"], 2)

            # Create mock old log beyond 30 days retention
            old_date = (datetime.date.today() - datetime.timedelta(days=35)).isoformat()
            old_file = os.path.join(tmp_log_dir, f"app_{old_date}.log")
            with open(old_file, "w") as f:
                f.write("Old log message\n")

            # Create mock recent log within 30 days
            recent_date = (datetime.date.today() - datetime.timedelta(days=10)).isoformat()
            recent_file = os.path.join(tmp_log_dir, f"app_{recent_date}.log")
            with open(recent_file, "w") as f:
                f.write("Recent log message\n")

            self.assertEqual(len(logger.list_logs()), 3)

            # Run cleanup
            removed = logger.cleanup_old_logs(max_days=30)
            self.assertIn(f"app_{old_date}.log", removed)
            self.assertFalse(os.path.exists(old_file))
            self.assertTrue(os.path.exists(recent_file))

            # Verify list_logs only has 2 files now
            remaining = [l["filename"] for l in logger.list_logs()]
            self.assertIn(f"app_{recent_date}.log", remaining)
            self.assertNotIn(f"app_{old_date}.log", remaining)

    def test_system_config_manager_and_first_launch(self):
        """Verifies system-specific configuration files in ~/.upside-ai/config on first launch and preservation."""
        from src.utils.config_manager import ensure_system_configs, resolve_active_config_path

        with tempfile.TemporaryDirectory() as tmp_home:
            # 1. First launch: ensure_system_configs should create tmp_home/config and copy config.yaml
            active_cfg = ensure_system_configs(project_config_dir="config", custom_home=tmp_home)
            self.assertTrue(os.path.isfile(active_cfg))
            self.assertEqual(active_cfg, os.path.join(tmp_home, "config", "config.yaml"))

            with open(active_cfg, "r") as f:
                loaded = yaml.safe_load(f)
            self.assertIn("cameras", loaded)

            # 2. Modify config in system config dir
            loaded["web"]["port"] = 9999
            with open(active_cfg, "w") as f:
                yaml.safe_dump(loaded, f)

            # 3. Subsequent launch: ensure_system_configs must NOT overwrite customized config
            active_cfg_2 = ensure_system_configs(project_config_dir="config", custom_home=tmp_home)
            with open(active_cfg_2, "r") as f:
                loaded_2 = yaml.safe_load(f)
            self.assertEqual(loaded_2["web"]["port"], 9999)

            # 4. resolve_active_config_path with None -> returns system config
            resolved = resolve_active_config_path(cli_config_arg=None, project_config_dir="config", custom_home=tmp_home)
            self.assertEqual(resolved, active_cfg)

            # 5. resolve_active_config_path with custom file
            custom_file = os.path.join(tmp_home, "custom.yaml")
            with open(custom_file, "w") as f:
                yaml.safe_dump({"custom": True}, f)
            resolved_custom = resolve_active_config_path(cli_config_arg=custom_file, project_config_dir="config", custom_home=tmp_home)
            self.assertEqual(resolved_custom, os.path.abspath(custom_file))

    def test_settings_persist_to_active_config_and_system_info(self):
        """Verifies changes made in settings save into the active config file and system_info exposes paths."""
        from src.pipeline import MultiCameraPipeline
        from src.web.server import WebServer, get_system_info

        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_file = os.path.join(tmp_dir, "config.yaml")
            with open("config/config.yaml", "r") as f:
                orig_cfg = yaml.safe_load(f)
            with open(cfg_file, "w") as f:
                yaml.safe_dump(orig_cfg, f)

            pipeline = MultiCameraPipeline(orig_cfg, simulate=True, config_path=cfg_file)
            server = WebServer(pipeline, config_path=cfg_file)

            # Verify system_info payload includes config_path and logs_dir
            status, info = server.handle_api("GET", "/api/system_info", {}, {})
            self.assertEqual(status, 200)
            self.assertEqual(info["host"]["config_path"], cfg_file)
            self.assertIn(".upside-ai/logs", info["host"]["logs_dir"])

            # Verify settings change (e.g. model toggle) persists into cfg_file
            status, res = server.handle_api("POST", "/api/models/toggle", {}, {"model_id": "human_detector", "enabled": False})
            self.assertEqual(status, 200)

            with open(cfg_file, "r") as f:
                persisted = yaml.safe_load(f)
            self.assertFalse(persisted["models"]["human_detector"]["enabled"])

    def test_system_restart_api(self):
        """Verifies /api/system/restart triggers graceful restart response."""
        import threading
        from src.pipeline import MultiCameraPipeline
        from src.web.server import WebServer
        from src.utils.auto_updater import AutoUpdater

        restarted = threading.Event()
        def mock_restart():
            restarted.set()

        pipeline = MultiCameraPipeline({"cameras": []}, simulate=True)
        updater = AutoUpdater({"auto_update": {"enabled": False}}, restart_callback=mock_restart)
        server = WebServer(pipeline, auto_updater=updater)

        status, payload = server.handle_api("POST", "/api/system/restart", {}, {})
        self.assertEqual(status, 200)
        self.assertTrue(payload["success"])
        self.assertEqual(payload["status"], "restarting")

        # Wait for deferred restart thread to execute callback
        self.assertTrue(restarted.wait(timeout=2.5))

    def test_face_history_web_api(self):
        """Verifies face history, unidentified capture, stats, and enrollment endpoints."""
        import numpy as np
        from src.pipeline import MultiCameraPipeline
        from src.web.server import WebServer

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = os.path.join(tmp_dir, "face_history.db")
            face_json = os.path.join(tmp_dir, "faces.json")
            cfg = {
                "cameras": [],
                "face_db": {
                    "path": face_json,
                    "history_db_path": db_path,
                },
            }
            pipeline = MultiCameraPipeline(cfg, simulate=True)
            server = WebServer(pipeline)

            try:
                # 1. Record an identified sighting and an unidentified sighting via pipeline face history db
                emb_jane = np.random.randn(512).astype(np.float32)
                is_new1, cnt1, res1 = pipeline.face_history_db.log_sighting(
                    camera_id="cam_00",
                    name="Jane Doe",
                    similarity=0.92,
                    is_identified=True,
                    track_id=1,
                    thumbnail="data:image/jpeg;base64,mock",
                )
                self.assertTrue(is_new1)
                self.assertEqual(cnt1, 1)

                # Record repeat sighting within cooldown -> detection_count becomes 2
                is_new2, cnt2, res1_repeat = pipeline.face_history_db.log_sighting(
                    camera_id="cam_00",
                    name="Jane Doe",
                    similarity=0.94,
                    is_identified=True,
                    track_id=1,
                )
                self.assertFalse(is_new2)
                self.assertEqual(cnt2, 2)

                # Record unidentified face with embedding
                is_new3, cnt3, res_unid = pipeline.face_history_db.log_sighting(
                    camera_id="cam_00",
                    name="Unidentified",
                    similarity=0.35,
                    is_identified=False,
                    track_id=5,
                    thumbnail="data:image/jpeg;base64,unid",
                    embedding=emb_jane,
                )
                face_id = res_unid["face_id"]
                self.assertIsNotNone(face_id)

                # 2. Test GET /api/faces/history (ordered by last_seen DESC)
                status, hist = server.handle_api("GET", "/api/faces/history", {"limit": ["10"]}, {})
                self.assertEqual(status, 200)
                self.assertEqual(len(hist["sightings"]), 2)
                self.assertEqual(hist["sightings"][0]["name"], "Unidentified")
                self.assertEqual(hist["sightings"][1]["name"], "Jane Doe")
                self.assertEqual(hist["sightings"][1]["detection_count"], 2)

                # 3. Test GET /api/faces/unidentified
                status, unid = server.handle_api("GET", "/api/faces/unidentified", {}, {})
                self.assertEqual(status, 200)
                self.assertEqual(len(unid["unidentified"]), 1)
                self.assertEqual(unid["unidentified"][0]["face_id"], face_id)

                # 4. Test GET /api/faces/stats
                status, stats_res = server.handle_api("GET", "/api/faces/stats", {}, {})
                self.assertEqual(status, 200)
                stats = stats_res["stats"]
                self.assertEqual(stats["total_detections"], 3)
                self.assertEqual(stats["events_count"], 2)
                self.assertEqual(stats["unique_identified"], 1)
                self.assertEqual(stats["pending_unidentified"], 1)
                self.assertIn("Jane Doe", [top["name"] for top in stats["top_identities"]])

                # 4b. Test GET /api/faces/grouped
                status, grouped_res = server.handle_api("GET", "/api/faces/grouped", {}, {})
                self.assertEqual(status, 200)
                self.assertIn("groups", grouped_res)
                g_names = [g["name"] for g in grouped_res["groups"]]
                self.assertIn("Jane Doe", g_names)
                self.assertIn("Unidentified", g_names)
                jane_group = next(g for g in grouped_res["groups"] if g["name"] == "Jane Doe")
                self.assertEqual(jane_group["total_detections"], 2)
                self.assertGreaterEqual(len(jane_group["recent_sightings"]), 1)

                # 4c. Test GET /api/identities rich profiles
                pipeline.face_db.add_identity("Jane Doe", emb_jane, thumbnail="data:image/jpeg;base64,jane_thumb")
                status, id_res = server.handle_api("GET", "/api/identities", {}, {})
                self.assertEqual(status, 200)
                self.assertIn("profiles", id_res)
                jane_prof = next(p for p in id_res["profiles"] if p["name"] == "Jane Doe")
                self.assertEqual(jane_prof["total_detections"], 2)
                self.assertEqual(jane_prof["sample_count"], 1)
                self.assertEqual(jane_prof["thumbnail"], "data:image/jpeg;base64,jane_thumb")

                # 5. Test POST /api/faces/enroll_unidentified
                status, enroll_res = server.handle_api(
                    "POST",
                    "/api/faces/enroll_unidentified",
                    {},
                    {"face_id": face_id, "name": "Jane Enrolled"},
                )
                self.assertEqual(status, 200)
                self.assertTrue(enroll_res["success"])
                self.assertEqual(enroll_res["name"], "Jane Enrolled")

                # Verify identity is now in face DB
                self.assertIn("Jane Enrolled", pipeline.face_db.list_identities())

                # Verify unidentified list now omits the enrolled face
                status, unid_after = server.handle_api("GET", "/api/faces/unidentified", {}, {})
                self.assertEqual(status, 200)
                self.assertEqual(len(unid_after["unidentified"]), 0)

                # 6. Test DELETE /api/faces/history/<id> and POST /api/faces/history/clear
                sighting_id = hist["sightings"][0]["id"]
                status, del_res = server.handle_api("DELETE", f"/api/faces/history/{sighting_id}", {}, {})
                self.assertEqual(status, 200)
                self.assertTrue(del_res["success"])

                status, clear_res = server.handle_api("POST", "/api/faces/history/clear", {}, {})
                self.assertEqual(status, 200)
                self.assertTrue(clear_res["success"])

                status, hist_empty = server.handle_api("GET", "/api/faces/history", {}, {})
                self.assertEqual(len(hist_empty["sightings"]), 0)
            finally:
                pipeline.stop()


class TestFaceHistoryDatabase(unittest.TestCase):

    def test_history_database_lifecycle(self):
        from src.utils.face_history_db import FaceHistoryDatabase

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = os.path.join(tmp_dir, "test_faces.db")
            db = FaceHistoryDatabase(db_path=db_path, cooldown_s=10.0)

            # Record sightings
            is_new, cnt, s1 = db.log_sighting(
                camera_id="cam_0",
                name="Alice",
                similarity=0.91,
                is_identified=True,
            )
            self.assertTrue(is_new)
            self.assertEqual(cnt, 1)

            # Within cooldown -> increments detection_count
            is_new_dup, cnt_dup, s1_dup = db.log_sighting(
                camera_id="cam_0",
                name="Alice",
                similarity=0.95,
                is_identified=True,
            )
            self.assertFalse(is_new_dup)
            self.assertEqual(cnt_dup, 2)

            # Record unidentified sighting
            emb = np.random.randn(512).astype(np.float32)
            is_new_u, cnt_u, u1 = db.log_sighting(
                camera_id="cam_0",
                name="Unidentified",
                similarity=0.3,
                is_identified=False,
                track_id=1,
                thumbnail="data:image/jpeg;base64,abc",
                embedding=emb,
            )
            self.assertEqual(u1["is_identified"], False)

            # Query sightings
            sightings = db.get_history(limit=10)
            self.assertEqual(len(sightings), 2)

            # Query unidentified
            unid_list = db.get_unidentified_faces()
            self.assertEqual(len(unid_list), 1)
            self.assertEqual(unid_list[0]["face_id"], u1["face_id"])

            # Verify embedding retrieved
            emb_retrieved = db.get_unidentified_embedding(u1["face_id"])
            self.assertIsNotNone(emb_retrieved)
            np.testing.assert_allclose(emb_retrieved, emb.tolist(), atol=1e-5)

            # Mark enrolled
            self.assertTrue(db.enroll_unidentified_face(u1["face_id"], "Bob"))
            self.assertEqual(len(db.get_unidentified_faces()), 0)

            # Stats
            stats = db.get_stats()
            self.assertEqual(stats["total_detections"], 3)
            self.assertEqual(stats["events_count"], 2)
            self.assertEqual(stats["unique_identified"], 2)

            # Grouped by label query
            groups = db.get_history_grouped_by_label()
            self.assertGreaterEqual(len(groups), 1)
            g_names = [g["name"] for g in groups]
            self.assertIn("Alice", g_names)
            alice_group = next(g for g in groups if g["name"] == "Alice")
            self.assertEqual(alice_group["total_detections"], 2)
            self.assertEqual(len(alice_group["recent_sightings"]), 1)

            # Person stats
            p_stats = db.get_person_stats("Alice")
            self.assertEqual(p_stats["total_detections"], 2)
            self.assertEqual(p_stats["events_count"], 1)

            db.close()


class TestSystemRecoveryAndLogger(unittest.TestCase):
    """Tests for dedicated daily rolling system logger and fail-safe process supervisor."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="upside_syslog_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_system_logger_lifecycle(self):
        from src.utils.system_logger import SystemLogger
        logger = SystemLogger(log_dir=self.tmp_dir, max_retention_days=14)

        # Log all lifecycle events
        logger.log("START", "System test started", pid=1234, backend="test")
        logger.log("STATUS_CHANGE", "cam_01 state: connecting -> live")
        logger.log("CRASH", "Worker crashed", pid=1234, exit_code=134, signal="SIGABRT", reason="wait kernel -1301", uptime="120s")
        logger.log("RECOVERY", "Hardware recovery action [SUCCESS]: cleared locks")
        logger.log("RESTART", "Auto-restarting system (attempt 1) in 1.0s: wait kernel -1301")
        logger.log("STOP", "Clean shutdown")

        # Verify daily file exists
        today = datetime.date.today().isoformat()
        expected_file = os.path.join(self.tmp_dir, f"system_{today}.log")
        self.assertTrue(os.path.isfile(expected_file))

        # Test read_log
        res = logger.read_log(date_str=today, tail=50)
        self.assertTrue(res["exists"])
        self.assertGreaterEqual(res["total_lines"], 6)
        content = res["content"]
        self.assertIn("[START]", content)
        self.assertIn("[STATUS_CHANGE]", content)
        self.assertIn("[CRASH]", content)
        self.assertIn("wait kernel -1301", content)
        self.assertIn("[RECOVERY]", content)
        self.assertIn("[RESTART]", content)
        self.assertIn("[STOP]", content)

        # Test list_logs
        logs = logger.list_logs()
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["filename"], f"system_{today}.log")
        self.assertEqual(logs[0]["type"], "system")

        # Test safe get_log_filepath
        path, fname = logger.get_log_filepath(f"system_{today}.log")
        self.assertEqual(path, expected_file)
        self.assertEqual(fname, f"system_{today}.log")

        # Test old log pruning
        old_file = os.path.join(self.tmp_dir, "system_2020-01-01.log")
        with open(old_file, "w") as f:
            f.write("[2020-01-01 00:00:00.000] [START] Ancient log\n")
        deleted = logger.cleanup_old_logs()
        self.assertIn("system_2020-01-01.log", deleted)
        self.assertFalse(os.path.exists(old_file))

    def test_supervisor_clean_exit(self):
        from src.utils.supervisor import ProcessSupervisor
        cmd = [sys.executable, "-c", "import sys; sys.exit(0)"]
        supervisor = ProcessSupervisor(cmd, max_restarts=2, initial_backoff_s=0.1)
        exit_code = supervisor.run()
        self.assertEqual(exit_code, 0)
        self.assertEqual(supervisor.restart_count, 0)

    def test_supervisor_crash_detection_and_recovery(self):
        from src.utils.supervisor import ProcessSupervisor
        # Child script simulates Axelera L0::Exception -1301 abort
        script = (
            "import sys\n"
            "sys.stderr.write('[STATUS] frames=2576\\n')\n"
            "sys.stderr.write('[ERROR][waitForQueueBinaryCompletion]: Wait kernel failed with return code -1301.\\n')\n"
            "sys.stderr.write('terminate called after throwing an instance of \\'L0::Exception\\'\\n')\n"
            "sys.stderr.write('Aborted\\n')\n"
            "sys.exit(134)\n"
        )
        cmd = [sys.executable, "-c", script]
        # max_restarts=1 so it crashes, diagnoses, attempts recovery, and exits after 1 restart
        supervisor = ProcessSupervisor(cmd, max_restarts=1, initial_backoff_s=0.1)
        exit_code = supervisor.run()
        self.assertEqual(exit_code, 134)
        self.assertEqual(supervisor.restart_count, 1)

        # Verify failure reason extracted
        reason = supervisor._extract_crash_reason()
        self.assertIn("1301", reason)
        self.assertIn("Level-Zero", reason)

        # Also verify -1402 diagnostic mapping
        supervisor.output_buffer.clear()
        supervisor.output_buffer.append("[ERROR][waitForQueueBinaryCompletion]: Wait kernel failed with return code -1402.")
        supervisor.output_buffer.append("terminate called after throwing an instance of 'L0::Exception'")
        reason_1402 = supervisor._extract_crash_reason()
        self.assertIn("1402", reason_1402)
        self.assertIn("Level-Zero", reason_1402)

    def test_web_api_system_logs(self):
        from src.pipeline import MultiCameraPipeline
        from src.web.server import WebServer
        from src.utils.system_logger import SystemLogger, _SYSTEM_LOGGER_INSTANCE

        # Setup temporary system logger
        import src.utils.system_logger as sl_module
        orig_sys_logger = sl_module._SYSTEM_LOGGER_INSTANCE
        test_sys_logger = SystemLogger(log_dir=self.tmp_dir)
        sl_module._SYSTEM_LOGGER_INSTANCE = test_sys_logger

        try:
            test_sys_logger.log("START", "Web API test start", pid=9999)
            cfg = {
                "system": {"target_fps": 10},
                "cameras": [],
                "pipeline": {"models": {}},
                "web": {"enabled": False},
            }
            pipe = MultiCameraPipeline(cfg, simulate=True)
            srv = WebServer(pipe, host="127.0.0.1", port=0, use_https=False)

            # Test /api/logs/list
            status, payload = srv.handle_api("GET", "/api/logs/list", {}, {})
            self.assertEqual(status, 200)
            self.assertIn("system_logs", payload)
            self.assertGreaterEqual(len(payload["system_logs"]), 1)

            # Test /api/logs/view with system log
            today = datetime.date.today().isoformat()
            status, view_payload = srv.handle_api("GET", "/api/logs/view", {"filename": f"system_{today}.log", "tail": "10"}, {})
            self.assertEqual(status, 200)
            self.assertTrue(view_payload.get("exists"))
            self.assertIn("Web API test start", view_payload.get("content", ""))
        finally:
            sl_module._SYSTEM_LOGGER_INSTANCE = orig_sys_logger


if __name__ == "__main__":
    unittest.main()

