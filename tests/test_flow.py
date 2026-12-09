"""Queue priority, file download, and one stub round."""

from __future__ import annotations

import io
import json
import os
import sys
import threading
import unittest
import wave
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpu_worker.client import WorkerClient
from gpu_worker.config import PROCESSING_KEY, QUEUE_KEYS, Settings
from gpu_worker.engines import StubImageEngine, StubVoiceEngine, mix_noise
from gpu_worker.fileclient import FileClient
from gpu_worker.fileserver import FileStore, make_handler
from gpu_worker.jobs import JobError, build_job
from gpu_worker.queue import JobQueue
from gpu_worker.worker import WorkerStop, run_once
from tests.support import FakeRedis


def _wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x10" * 200)
    return buffer.getvalue()


def _pcm_samples(blob: bytes):
    import numpy as np

    with wave.open(io.BytesIO(blob), "rb") as src:
        frames = src.readframes(src.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32)


def _difference_wav(left: bytes, right: bytes) -> bytes:
    import numpy as np

    diff = np.clip(_pcm_samples(left) - _pcm_samples(right), -32768, 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(8000)
        dst.writeframes(diff.tobytes())
    return out.getvalue()


def _zero_crossings(samples) -> int:
    import numpy as np

    signs = np.sign(samples)
    signs[signs == 0] = 1
    return int(np.sum(signs[1:] * signs[:-1] < 0))


class FlowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.id().replace(".", "_"))
        # Unique directory under the workspace so the test can write.
        root = Path(__file__).resolve().parents[1] / "data" / "test-files" / self.tmp.name
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.settings = replace(
            Settings.from_env(),
            file_api_token="test-token",
            file_root=str(root),
            file_api_host="127.0.0.1",
            file_api_port=0,
            max_upload_bytes=5_000_000,
            visibility_seconds=10,
            max_attempts=2,
            image_engine="stub",
            result_ttl_seconds=3600,
        )
        self.store = FileStore(root)
        self.httpd = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(self.store, self.settings),
        )
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.settings = replace(self.settings, file_api_url=f"http://127.0.0.1:{self.port}")
        self.redis = FakeRedis()
        self.queue = JobQueue(self.redis, self.settings)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_file_roundtrip_and_auth(self):
        client = FileClient(self.settings.file_api_url, self.settings.file_api_token)
        meta = client.put(b"seed-bytes", "image/png", filename="seed.png")
        data, content_type = client.get(meta["file_id"])
        self.assertEqual(data, b"seed-bytes")
        self.assertEqual(content_type, "image/png")
        request = Request(self.settings.file_api_url + "/v1/files/" + meta["file_id"])
        with self.assertRaises(HTTPError) as raised:
            urlopen(request, timeout=5)
        self.assertEqual(raised.exception.code, 401)
        raised.exception.close()
        with urlopen(self.settings.file_api_url + "/health", timeout=5) as response:
            self.assertEqual(json.loads(response.read())["ok"], True)

    def test_combined_intensity_is_kept_and_the_stronger_bin_is_used(self):
        from gpu_worker.jobs import strongest_intensity

        job = build_job(
            challenge_id="c1",
            kind="face",
            input_file_id="seed",
            spec={"variation_type": "lighting_edit+pose_edit", "intensity": "light+far"},
        )
        self.assertEqual(job["spec"]["intensity"], "light+far")
        self.assertEqual(strongest_intensity("light+far"), "far")
        self.assertEqual(strongest_intensity("medium+medium"), "medium")

    def test_image_request_keeps_the_miner_type_attribute(self):
        from gpu_worker.engines import image_request

        request = image_request(
            {
                "variation_type": "pose_edit+expression_edit",
                "intensity": "light+far",
                "description": "turn the head and change the expression",
                "detail": "near profile",
            }
        )
        # miner/generate_variations.py reads these with getattr, not dict.get.
        self.assertEqual(getattr(request, "type", None), "pose_edit+expression_edit")
        self.assertEqual(request.intensity, "far")
        self.assertIn("20 degrees", request.description)
        self.assertIn("strongly", request.description)
        self.assertNotIn("near profile", request.description)
        self.assertIn("same background", request.description)
        self.assertIn("same lighting", request.description)
        self.assertLess(
            request.description.find("expression"),
            request.description.find("pose"),
        )
        self.assertNotIn("same mouth", request.description)

    def test_file_client_reuses_a_deleted_input(self):
        from gpu_worker.fileclient import FileClient, FileClientError

        client = FileClient("http://files.example", "token")
        calls = {"n": 0}

        def request(method, path, data=None, headers=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return 200, {"Content-Type": "image/png"}, b"seed-bytes"
            raise FileClientError(f"{method} {path} failed: 404 not found")

        client._request = request
        first, kind = client.get("seed-id")
        second, kind2 = client.get("seed-id")
        self.assertEqual(first, b"seed-bytes")
        self.assertEqual(second, b"seed-bytes")
        self.assertEqual(kind, kind2)

    def test_face_queue_is_ahead_of_voice(self):
        voice = build_job(
            challenge_id="c1",
            kind="voice",
            input_file_id="a" * 32,
            spec={
                "variation_type": "whisper",
                "noise": "high",
                "target_text": "hello",
            },
        )
        face = build_job(
            challenge_id="c1",
            kind="face",
            input_file_id="b" * 32,
            spec={"variation_type": "background_out", "intensity": "far"},
        )
        early = build_job(
            challenge_id="c1",
            kind="face",
            input_file_id="b" * 32,
            spec={"variation_type": "background_in", "intensity": "light"},
        )
        self.queue.enqueue(early)
        self.queue.enqueue(voice)
        self.queue.enqueue(face)
        again = self.queue.enqueue(early)
        self.assertEqual(again, early["id"])
        self.assertEqual(len(self.redis.lists[QUEUE_KEYS["face"]]), 2)
        first = self.queue.claim_next("worker-a")
        second = self.queue.claim_next("worker-a")
        third = self.queue.claim_next("worker-a")
        self.assertEqual(first["spec"]["variation_type"], "background_in")
        self.assertEqual(second["spec"]["variation_type"], "background_out")
        self.assertEqual(third["kind"], "voice")
        self.assertIsNone(self.queue.claim_next("worker-a"))

    def test_a_newer_face_runs_before_an_older_voice(self):
        older_face = build_job(
            challenge_id="older",
            kind="face",
            input_file_id="b" * 32,
            spec={"variation_type": "background_in", "intensity": "light"},
        )
        older_voice = build_job(
            challenge_id="older",
            kind="voice",
            input_file_id="a" * 32,
            spec={
                "variation_type": "neutral",
                "noise": "none",
                "target_text": "hello",
            },
        )
        newer_face = build_job(
            challenge_id="newer",
            kind="face",
            input_file_id="c" * 32,
            spec={"variation_type": "background_out", "intensity": "far"},
        )
        self.queue.enqueue(older_face)
        self.queue.enqueue(older_voice)
        self.queue.enqueue(newer_face)
        first = self.queue.claim_next("worker-a")
        second = self.queue.claim_next("worker-a")
        third = self.queue.claim_next("worker-a")
        self.assertEqual(first["challenge_id"], "older")
        self.assertEqual(first["kind"], "face")
        self.assertEqual(second["challenge_id"], "newer")
        self.assertEqual(second["kind"], "face")
        self.assertEqual(third["challenge_id"], "older")
        self.assertEqual(third["kind"], "voice")

    def test_background_out_keeps_pose_and_says_outdoors(self):
        from gpu_worker.jobs import face_prompt

        prompt = face_prompt("background_out", "far", description="also add side lighting").lower()
        self.assertIn("outdoor", prompt)
        self.assertIn("fully redraw", prompt)
        self.assertIn("daylight", prompt)
        self.assertIn("skin tone", prompt)
        self.assertIn("same head angle", prompt)
        self.assertNotIn("side lighting", prompt)
        self.assertIn("do not paste", prompt)
        self.assertIn("face stays large", prompt)

    def test_a_quiet_expression_is_stated_before_the_louder_edit(self):
        from gpu_worker.jobs import face_prompt, pose_retry_prompt

        prompt = face_prompt("lighting_edit+expression_edit", "far+light")
        self.assertLess(prompt.find("closed-mouth"), prompt.find("hard key light"))
        self.assertIn("expression change is mandatory", prompt)
        self.assertIn("obvious even under the other, stronger edit", prompt)
        self.assertNotIn("same mouth", prompt)
        lighting_pose = face_prompt("lighting_edit+pose_edit", "medium+far")
        self.assertIn("same eyes, nose, mouth", lighting_pose)
        self.assertIn("same facial expression", lighting_pose)
        retry = pose_retry_prompt("far", keep_expression=True)
        self.assertIn("expression already in this picture", retry)
        self.assertNotIn("same mouth", retry)
        self.assertIn("same lighting", retry)

    def test_rejects_a_screen_with_one_cue(self):
        with self.assertRaises(JobError):
            build_job(
                challenge_id="c1",
                kind="screen",
                input_file_id="c" * 32,
                spec={"device": "phone", "cues": ["moire_pixel_grid"]},
            )

    def test_stalled_job_is_requeued(self):
        job = build_job(
            challenge_id="c1",
            kind="face",
            input_file_id="d" * 32,
            spec={"variation_type": "background_in", "intensity": "medium"},
        )
        self.queue.enqueue(job)
        claimed = self.queue.claim_next("worker-a")
        self.redis.hset(f"gw:job:{claimed['id']}", mapping={"claimed_at": "1", "attempt": "1"})
        requeued = self.queue.reap("worker-b")
        self.assertEqual(requeued, 1)
        self.assertEqual(self.redis.lrange(PROCESSING_KEY, 0, -1), [])
        again = self.queue.claim_next("worker-b")
        self.assertEqual(again["id"], claimed["id"])
        self.assertEqual(again["attempt"], 2)

    def test_stub_round_downloads_and_finishes_faces_first(self):
        client = WorkerClient(self.redis, self.settings)
        faces = [
            {"variation_type": "background_in", "intensity": "light"},
            {"variation_type": "background_out", "intensity": "far"},
        ]
        voices = [
            {
                "variation_type": "neutral",
                "noise": "none",
                "target_text": "one two",
                "language": "en",
            },
            {
                "variation_type": "angry",
                "noise": "high",
                "target_text": "one two",
                "language": "en",
            },
        ]
        screen = {"device": "laptop", "cues": ["moire_pixel_grid", "edge_crop_cues"]}
        job_ids = client.submit_round(
            challenge_id="round-1",
            image=b"\x89PNG-seed",
            face_requests=faces,
            screen_request=screen,
            wav=_wav_bytes(),
            voice_requests=voices,
        )
        self.assertEqual(len(job_ids), 5)
        files = FileClient(self.settings.file_api_url, self.settings.file_api_token)
        finished = []
        seen = set()
        for _ in range(5):
            self.assertTrue(
                run_once(
                    self.queue,
                    files,
                    StubImageEngine(),
                    StubVoiceEngine(),
                    self.settings,
                )
            )
            for job_id in job_ids:
                if job_id in seen:
                    continue
                result = self.queue.get_result(job_id)
                if not result:
                    continue
                seen.add(job_id)
                finished.append(result["kind"])
                self.assertEqual(result["status"], "done")
                if result["kind"] in {"face", "screen"}:
                    body, content_type = files.get(result["output_file_id"])
                    self.assertEqual(body, b"\x89PNG-seed")
                    self.assertEqual(content_type, "image/png")
                if result["kind"] == "voice":
                    body, content_type = files.get(result["output_file_id"])
                    self.assertEqual(content_type, "audio/wav")
                    self.assertGreater(len(body), 40)
        self.assertEqual(finished, ["face", "face", "screen", "voice", "voice"])
        with self.assertRaises(RuntimeError):
            client.fetch(self.queue.get_result(job_ids[0]))

    def test_noise_changes_a_pcm_wav(self):
        import wave

        import numpy as np

        clean = _wav_bytes()
        self.assertEqual(mix_noise(clean, "none"), clean)
        self.assertNotEqual(mix_noise(clean, "high"), clean)
        light = mix_noise(clean, "light")
        high = mix_noise(clean, "high")

        def rms(blob: bytes) -> float:
            with wave.open(io.BytesIO(blob), "rb") as src:
                frames = src.readframes(src.getnframes())
            samples = np.frombuffer(frames, dtype="<i2").astype(np.float32)
            return float(np.sqrt(np.mean(samples ** 2)))

        speech = rms(clean)
        # Residual is the noise. Light stays further under the voice than high.
        light_noise = rms(_difference_wav(clean, light))
        high_noise = rms(_difference_wav(clean, high))
        self.assertLess(light_noise, speech / 8)
        self.assertGreater(high_noise, light_noise)
        self.assertLess(high_noise, speech / 2)

    def test_style_keeps_a_small_emotion_on_the_same_voice(self):
        import importlib.util
        import math
        import struct
        import tempfile
        import wave

        import numpy as np

        path = Path(__file__).resolve().parents[1] / "scripts" / "voice_clone.py"
        spec = importlib.util.spec_from_file_location("voice_clone", path)
        voice_clone = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(voice_clone)

        def sine(folder: Path, name: str) -> Path:
            rate = 16000
            n = int(rate * 0.5)
            samples = [
                int(8000 * math.sin(2 * math.pi * 200 * (i / rate)))
                for i in range(n)
            ]
            out = folder / name
            with wave.open(str(out), "wb") as dst:
                dst.setnchannels(1)
                dst.setsampwidth(2)
                dst.setframerate(rate)
                dst.writeframes(struct.pack("<" + "h" * len(samples), *samples))
            return out

        def load(file: Path):
            with wave.open(str(file), "rb") as src:
                frames = src.readframes(src.getnframes())
            return np.frombuffer(frames, dtype="<i2").astype(np.float32)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = load(sine(root, "neutral.wav"))
            neutral = sine(root, "plain.wav")
            voice_clone._style_wav(str(neutral), "neutral")
            self.assertTrue(np.array_equal(load(neutral), original))

            surprised = sine(root, "surprised.wav")
            voice_clone._style_wav(str(surprised), "surprised")
            onset = load(surprised)[: int(0.12 * 16000)]
            # A pitch rise adds zero crossings on the onset. The tail stays.
            self.assertGreater(_zero_crossings(onset), _zero_crossings(original[: len(onset)]))

            whisper = sine(root, "whisper.wav")
            voice_clone._style_wav(str(whisper), "whisper")
            whispered = load(whisper)
            self.assertLess(float(np.sqrt(np.mean(whispered ** 2))), 0.7 * float(np.sqrt(np.mean(original ** 2))))
            self.assertGreater(float(np.max(np.abs(whispered))), 500)

            excited = sine(root, "excited.wav")
            voice_clone._style_wav(str(excited), "excited")
            angry = sine(root, "angry.wav")
            voice_clone._style_wav(str(angry), "angry")
            self.assertFalse(np.array_equal(load(excited), original))
            self.assertLess(float(np.max(np.abs(load(angry)))), 20000)
            self.assertLess(
                voice_clone.SPEED["excited"] - 1.0,
                0.12,
            )
            self.assertGreater(voice_clone.SPEED["whisper"], 0.9)

    def test_crash_returns_the_job_to_its_queue(self):
        class Boom:
            name = "boom"

            def generate(self, image_bytes, spec):
                raise RuntimeError("pipeline missing")

        uploaded = FileClient(self.settings.file_api_url, self.settings.file_api_token).put(
            b"\x89PNG-seed", "image/png", filename="seed.png"
        )
        job = build_job(
            challenge_id="c1",
            kind="face",
            input_file_id=uploaded["file_id"],
            spec={"variation_type": "background_in", "intensity": "light"},
        )
        self.queue.enqueue(job)
        with self.assertRaises(WorkerStop):
            run_once(self.queue, FileClient(self.settings.file_api_url, self.settings.file_api_token), Boom(), Boom(), self.settings)
        self.assertEqual(self.redis.lrange(PROCESSING_KEY, 0, -1), [])
        self.assertEqual(self.redis.lrange(QUEUE_KEYS["face"], 0, -1), [job["id"]])
        restored = self.queue.load(job["id"])
        self.assertEqual(restored["status"], "queued")
        self.assertEqual(restored["attempt"], 0)
        self.assertIsNone(self.queue.get_result(job["id"]))

    def test_finish_retries_a_dropped_socket(self):
        from redis.exceptions import TimeoutError as RedisTimeout

        uploaded = FileClient(self.settings.file_api_url, self.settings.file_api_token).put(
            b"\x89PNG-seed", "image/png", filename="seed.png"
        )
        job = build_job(
            challenge_id="c1",
            kind="face",
            input_file_id=uploaded["file_id"],
            spec={"variation_type": "background_in", "intensity": "light"},
        )
        self.queue.enqueue(job)
        claimed = self.queue.claim_next("worker-a")
        calls = {"n": 0}
        original = self.redis.pipeline

        def flaky():
            pipe = original()
            real_execute = pipe.execute

            def execute():
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RedisTimeout("timed out")
                return real_execute()

            pipe.execute = execute
            return pipe

        self.redis.pipeline = flaky
        self.queue.finish(claimed["id"], {"id": claimed["id"], "status": "done", "error": ""})
        self.assertGreaterEqual(calls["n"], 2)
        self.assertEqual(self.queue.get_result(claimed["id"])["status"], "done")
        self.assertEqual(self.redis.lrange(PROCESSING_KEY, 0, -1), [])

    def test_worker_rejects_grade_jobs(self):
        with self.assertRaises(JobError):
            build_job(
                challenge_id="c1",
                kind="grade_face",
                input_file_id="e" * 32,
                spec={"mode": "break"},
            )


class IdentityRestoreTests(unittest.TestCase):
    def test_swap_puts_the_seed_face_on_the_edit(self):
        import numpy as np
        from PIL import Image

        from gpu_worker.identity import restore_identity

        class Face:
            def __init__(self, embedding):
                self.bbox = (0, 0, 8, 8)
                self.normed_embedding = np.asarray(embedding, dtype="float32")

        class App:
            def __init__(self):
                self.calls = 0

            def get(self, _bgr):
                self.calls += 1
                # seed, edited, then the swapped frame
                if self.calls == 1:
                    return [Face([1.0, 0.0])]
                if self.calls == 2:
                    return [Face([0.0, 1.0])]
                return [Face([1.0, 0.0])]

        class Swapper:
            def __init__(self):
                self.called = False

            def get(self, img, target, source, paste_back=True):
                self.called = True
                self.target = target
                self.source = source
                return img

        seed = Image.new("RGB", (8, 8), (10, 20, 30))
        edited = Image.new("RGB", (8, 8), (200, 10, 10))
        swapper = Swapper()
        out = restore_identity(seed, edited, app=App(), swapper=swapper)
        self.assertTrue(swapper.called)
        self.assertEqual(out.size, edited.size)
        self.assertEqual(swapper.source.normed_embedding[0], 1.0)
        self.assertEqual(swapper.target.normed_embedding[1], 1.0)

    def test_missing_face_keeps_the_edit(self):
        from PIL import Image

        from gpu_worker.identity import restore_identity

        class App:
            def get(self, _bgr):
                return []

        class Swapper:
            def get(self, img, target, source, paste_back=True):
                raise AssertionError("swap should not run")

        edited = Image.new("RGB", (8, 8), (1, 2, 3))
        out = restore_identity(edited, edited, app=App(), swapper=Swapper())
        self.assertEqual(list(out.getdata()), list(edited.getdata()))

    def test_high_identity_is_not_swapped(self):
        import numpy as np
        from PIL import Image

        from gpu_worker.identity import restore_identity

        class Face:
            def __init__(self):
                self.bbox = (0, 0, 8, 8)
                self.normed_embedding = np.asarray([1.0, 0.0], dtype="float32")

        class App:
            def get(self, _bgr):
                return [Face()]

        class Swapper:
            def __init__(self):
                self.called = False

            def get(self, img, target, source, paste_back=True):
                self.called = True
                return img

        edited = Image.new("RGB", (8, 8), (4, 5, 6))
        swapper = Swapper()
        out = restore_identity(edited, edited, app=App(), swapper=swapper)
        self.assertFalse(swapper.called)
        self.assertEqual(list(out.getdata()), list(edited.getdata()))

    def test_a_copied_portrait_is_rejected(self):
        from PIL import Image

        from gpu_worker.identity import (
            break_studio_backdrop,
            loosen_reference,
            portrait_was_copied,
        )

        seed = Image.new("RGB", (40, 40), (240, 240, 240))
        seed.putpixel((20, 16), (20, 30, 40))
        pasted = seed.copy()
        pasted.putpixel((0, 0), (0, 80, 0))
        regenerated = Image.new("RGB", (40, 40), (30, 90, 40))
        self.assertTrue(portrait_was_copied(seed, pasted))
        self.assertFalse(portrait_was_copied(seed, regenerated))
        wiped = break_studio_backdrop(seed, "background_out", strength="moderate")
        self.assertEqual(wiped.size, seed.size)
        self.assertNotEqual(list(wiped.getdata())[0], list(seed.getdata())[0])
        hard = break_studio_backdrop(seed, "background_in", strength="hard")
        light = break_studio_backdrop(seed, "background_in", strength="light")
        self.assertEqual(hard.size, seed.size)
        self.assertEqual(light.size, seed.size)
        loose = loosen_reference(seed, "far")
        self.assertEqual(loose.size, seed.size)
        held = loosen_reference(seed, "hold")
        self.assertEqual(held.size, seed.size)

    def test_outdoor_identity_floor_is_stricter_than_indoor(self):
        from gpu_worker.identity import identity_floor

        self.assertGreater(identity_floor("background_out"), identity_floor("background_in"))
        self.assertGreater(identity_floor("background_in"), identity_floor(""))

    def test_skin_tone_moves_the_face_and_leaves_the_corner(self):
        import numpy as np
        from PIL import Image

        from gpu_worker.identity import keep_skin_tone

        seed = Image.new("RGB", (40, 40), (210, 40, 40))
        edited = Image.new("RGB", (40, 40), (40, 40, 210))
        toned = keep_skin_tone(seed, edited, amount=0.55)
        self.assertEqual(toned.size, edited.size)
        self.assertEqual(toned.getpixel((0, 0)), (40, 40, 210))
        center = toned.getpixel((20, 17))
        self.assertGreater(center[0], edited.getpixel((20, 17))[0])
        self.assertLess(center[2], edited.getpixel((20, 17))[2])
        self.assertIsInstance(np.asarray(toned), np.ndarray)

    def test_lighting_shifts_one_cheek_and_a_missed_smile_can_be_nudged(self):
        import numpy as np
        from PIL import Image

        from gpu_worker.identity import (
            apply_lighting,
            lock_attributes,
            nudge_smile,
            pose_shift_enough,
            restore_mouth,
        )

        gray = Image.new("RGB", (48, 64), (140, 140, 140))
        lit = apply_lighting(gray, "medium", direction=1)
        other = apply_lighting(gray, "medium", direction=-1)
        self.assertEqual(lit.size, gray.size)
        self.assertNotEqual(list(lit.getdata()), list(gray.getdata()))
        self.assertNotEqual(list(lit.getdata()), list(other.getdata()))
        # The corner is outside the face ellipse, so the backdrop stays.
        self.assertEqual(lit.getpixel((0, 0)), (140, 140, 140))
        locked = lock_attributes(
            gray,
            gray.copy(),
            {"variation_type": "lighting_edit+pose_edit", "intensity": "far+light"},
        )
        self.assertNotEqual(list(locked.getdata()), list(gray.getdata()))

        frontal = np.array([[20, 20], [40, 20], [30, 30], [24, 40], [36, 40]], dtype="float32")
        turned = frontal.copy()
        turned[2, 0] += 6
        self.assertFalse(pose_shift_enough(frontal, frontal, "light"))
        self.assertTrue(pose_shift_enough(frontal, turned, "light"))

        grid = Image.new("RGB", (80, 80), (0, 0, 0))
        for x in range(80):
            for y in range(80):
                grid.putpixel((x, y), (x * 3, y * 3, 40))
        smiled = nudge_smile(grid, frontal, 0.15)
        self.assertEqual(smiled.size, grid.size)
        self.assertNotEqual(list(smiled.getdata()), list(grid.getdata()))
        blank = Image.new("RGB", (80, 80), (0, 0, 0))
        marked = blank.copy()
        marked.putpixel((30, 40), (255, 0, 0))
        restored = restore_mouth(marked, blank, kps=frontal)
        self.assertEqual(restored.getpixel((0, 0)), (0, 0, 0))
        self.assertGreater(restored.getpixel((30, 40))[0], 200)

    def test_screen_replay_paints_cues_on_the_seed(self):
        from PIL import Image

        from gpu_worker.screen import apply_screen_replay

        seed = Image.new("RGB", (80, 100), (140, 120, 100))
        out = apply_screen_replay(
            seed,
            device="phone",
            cues=["moire_pixel_grid", "edge_crop_cues", "gamma_contrast_shift"],
        )
        self.assertEqual(out.size, seed.size)
        self.assertNotEqual(out.getpixel((40, 50)), seed.getpixel((40, 50)))
        self.assertLess(sum(out.getpixel((0, 0))), 80)

    def test_a_widened_face_box_is_pulled_back(self):
        from PIL import Image

        from gpu_worker.identity import correct_face_aspect

        seed = Image.new("RGB", (80, 80), (20, 20, 20))
        edited = seed.copy()
        for x in range(10, 60):
            for y in range(20, 50):
                edited.putpixel((x, y), (min(255, x * 4), 40, 40))
        widened = correct_face_aspect(
            seed,
            edited,
            seed_box=(20, 20, 40, 50),
            edit_box=(10, 20, 60, 50),
        )
        self.assertEqual(widened.size, edited.size)
        self.assertNotEqual(list(widened.getdata()), list(edited.getdata()))
        untouched = correct_face_aspect(
            seed,
            edited,
            seed_box=(10, 20, 40, 50),
            edit_box=(10, 20, 40, 50),
        )
        self.assertEqual(list(untouched.getdata()), list(edited.getdata()))


class SpeedTests(unittest.TestCase):
    def test_cpu_finish_overlaps_the_next_gpu_job(self):
        import time

        from gpu_worker.worker import Overlap

        order = []

        def render(job):
            if job == 2:
                time.sleep(0.05)
            order.append(("render", job))
            return job

        def finish(job, _rendered):
            if job == 1:
                time.sleep(0.2)
            order.append(("finish", job))

        overlap = Overlap()
        try:
            for job in (1, 2):
                rendered = render(job)
                overlap.handoff(finish, job, rendered)
        finally:
            overlap.close()
        self.assertLess(order.index(("render", 2)), order.index(("finish", 1)))

    def test_voice_model_loads_once_for_two_clips(self):
        import tempfile

        from gpu_worker.config import Settings
        from gpu_worker.engines import CommandVoiceEngine

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "voice_clone.py"
            script.write_text(
                "import json, sys\n"
                "from pathlib import Path\n"
                "marker = Path(__file__).with_name('loads.txt')\n"
                "count = int(marker.read_text()) + 1 if marker.exists() else 1\n"
                "marker.write_text(str(count))\n"
                "sys.stdout.write('GW ready\\n')\n"
                "sys.stdout.flush()\n"
                "for line in sys.stdin:\n"
                "    line = line.strip()\n"
                "    if line == 'stop':\n"
                "        break\n"
                "    req = json.loads(line)\n"
                "    Path(req['out']).write_bytes(b'RIFFstub')\n"
                "    sys.stdout.write('GW ok\\n')\n"
                "    sys.stdout.flush()\n",
                encoding="utf-8",
            )
            settings = replace(
                Settings.from_env(),
                voice_command=(
                    f"{sys.executable} {script} --ref {{ref}} --out {{out}} "
                    "--text-file {text_file} --variation {variation_type} --language {language}"
                ),
                voice_apply_noise=False,
                voice_timeout_seconds=10,
            )
            engine = CommandVoiceEngine(settings)
            try:
                spec = {
                    "variation_type": "neutral",
                    "noise": "none",
                    "target_text": "hello",
                    "language": "en",
                }
                self.assertTrue(engine.generate(b"wav", spec).startswith(b"RIFF"))
                self.assertTrue(engine.generate(b"wav", spec).startswith(b"RIFF"))
                self.assertEqual((root / "loads.txt").read_text(), "1")
            finally:
                engine.release()


if __name__ == "__main__":
    os.environ.setdefault("FILE_API_TOKEN", "test-token")
    unittest.main()
