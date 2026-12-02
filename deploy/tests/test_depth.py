"""Raw shared-memory transport and inference-owned preprocessing."""

import ast
import importlib.util
import io
import json
from pathlib import Path
import time
from typing import List
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import torch
import torch.nn.functional as F

from deploy.bridges.camera import PACKET_LENGTH, relay_frames
from deploy.bridges.depth import DepthSharedMemoryReader, DepthSharedMemoryWriter
from deploy.inference.depth import DepthInput, preprocess_depth


class DepthTest(unittest.TestCase):
    def test_matches_training_without_augmentation(self):
        package = importlib.util.find_spec("holosoma")
        source = Path(next(iter(package.submodule_search_locations))) / "managers/observation/terms/depth.py"
        cls = next(
            node for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == "WarpDepthImageObsTerm"
        )
        methods = []
        for method in cls.body:
            if isinstance(method, ast.FunctionDef) and method.name in (
                "_crop_depth_images", "_normalize_depth_images", "_process_depth_images"
            ):
                if method.name == "_process_depth_images":
                    end = next(
                        i for i, node in enumerate(method.body)
                        if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == "img" for target in node.targets)
                    )
                    method.body = method.body[:end] + ast.parse(
                        "return self._normalize_depth_images(depth_images)"
                    ).body
                methods.append(method)
        reference = ast.ClassDef(name="Reference", bases=[], keywords=[], body=methods, decorator_list=[])
        namespace = dict(torch=torch, F=F, List=List)
        module = ast.Module(body=[reference], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
        ref = namespace["Reference"]()
        ref._crop, ref._resize_hw, ref.clipping_range = (2, 0, 4, 4), (58, 87), (.3, 3.)
        edge = np.full((60, 106), .3, np.float32)
        edge[:, 53:] = 3.
        frames = [
            np.zeros((60, 106), np.float32), np.full((60, 106), 10, np.float32), edge,
            np.random.default_rng(7).uniform(-1, 5, (60, 106)).astype(np.float32),
        ]
        for frame in frames:
            expected = ref._process_depth_images(torch.from_numpy(frame)[None].clamp(.3, 3.))[0].numpy()
            np.testing.assert_array_equal(preprocess_depth(frame), expected)

    def test_bridge_preserves_raw_frame_and_sequence(self):
        name = "php_depth_test_" + uuid.uuid4().hex
        writer = DepthSharedMemoryWriter(name)
        reader = DepthSharedMemoryReader(name)
        try:
            first = np.linspace(.1, 4., 60 * 106, dtype=np.float32).reshape(60, 106)
            writer.publish(first, stamp=1.25)
            self.assertTrue(reader.poll(100))
            np.testing.assert_array_equal(reader.frame, first)
            self.assertEqual(reader.stamp, 1.25)
            self.assertEqual(reader.receive_count, 1)
            self.assertFalse(reader.poll())
            writer.publish(np.full((60, 106), 2., np.float32), stamp=2.5)
            self.assertTrue(reader.poll())
            self.assertEqual(reader.receive_count, 2)
            self.assertTrue(np.all(reader.frame == 2.))
        finally:
            reader.close()
            writer.close()

    def test_inference_owns_preprocessing(self):
        name = "php_depth_test_" + uuid.uuid4().hex
        writer = DepthSharedMemoryWriter(name)
        depth = DepthInput(name)
        try:
            raw = np.full((60, 106), 3., np.float32)
            writer.publish(raw, stamp=time.monotonic())
            self.assertTrue(depth.poll(100))
            self.assertEqual(depth.frame.shape, (1, 1, 58, 87))
            np.testing.assert_allclose(depth.frame, .5, atol=1e-6)
            np.testing.assert_array_equal(depth.reader.frame, raw)
        finally:
            depth.close()
            writer.close()

    def test_camera_relay_delivers_latest_raw_frame_to_inference(self):
        stream = io.BytesIO()
        for packet, frame_id, meters in ((1, 20, 1.), (2, 21, 2.), (4, 21, 3.), (3, 22, 4.)):
            raw = np.full((60, 106), meters, np.float32)
            with io.BytesIO() as buffer:
                meta = json.dumps({"packet_id": packet, "frame_number": frame_id})
                np.savez_compressed(buffer, depth=raw, meta=np.array(meta))
                payload = buffer.getvalue()
            stream.write(PACKET_LENGTH.pack(len(payload)))
            stream.write(payload)
        stream.seek(0)

        name = "php_depth_test_" + uuid.uuid4().hex
        writer = DepthSharedMemoryWriter(name)
        infer = DepthInput(name)
        try:
            with patch("builtins.print") as ready, self.assertRaises(EOFError):
                relay_frames(stream, writer)
            ready.assert_called_once_with(f"CAMERA_READY: raw depth shm {name}", flush=True)
            self.assertEqual(writer.sequence, 4)
            expected = np.full((60, 106), 2., np.float32)
            np.testing.assert_array_equal(infer.get_latest(), preprocess_depth(expected)[None, None])
            np.testing.assert_array_equal(infer.reader.frame, expected)
        finally:
            infer.close()
            writer.close()

    def test_reader_accepts_first_frame_after_writer_restart(self):
        name = "php_depth_test_" + uuid.uuid4().hex
        reader = DepthSharedMemoryReader(name)
        try:
            for meters in (1., 2.):
                writer = DepthSharedMemoryWriter(name)
                try:
                    writer.publish(np.full((60, 106), meters, np.float32))
                    self.assertTrue(reader.poll())
                    self.assertEqual(reader.sequence, 2)
                    self.assertTrue(np.all(reader.frame == meters))
                finally:
                    writer.close()
            self.assertEqual(reader.receive_count, 2)
        finally:
            reader.close()

    def test_single_writer(self):
        name = "php_depth_test_" + uuid.uuid4().hex
        writer = DepthSharedMemoryWriter(name)
        try:
            with self.assertRaisesRegex(RuntimeError, "already active"):
                DepthSharedMemoryWriter(name)
        finally:
            writer.close()


if __name__ == "__main__":
    unittest.main()
