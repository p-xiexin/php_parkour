"""Compare deploy output to deterministic statements extracted from training."""
import ast
from pathlib import Path
from typing import List
import unittest
from unittest.mock import Mock
import struct
import numpy as np
import torch
import torch.nn.functional as F
from deploy.bridges.depth import preprocess_depth, DepthPublisher

class DepthTest(unittest.TestCase):
    def test_matches_training_without_augmentation(self):
        root=Path(__file__).resolve().parents[2]
        source=root/'thirdparty/holosoma/src/holosoma/holosoma/managers/observation/terms/depth.py'
        cls=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='WarpDepthImageObsTerm')
        methods=[]
        for method in cls.body:
            if isinstance(method,ast.FunctionDef) and method.name in ('_crop_depth_images','_normalize_depth_images','_process_depth_images'):
                if method.name=='_process_depth_images':
                    end=next(i for i,n in enumerate(method.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='img' for t in n.targets))
                    method.body=method.body[:end]+ast.parse('return self._normalize_depth_images(depth_images)').body
                methods.append(method)
        reference=ast.ClassDef(name='Reference',bases=[],keywords=[],body=methods,decorator_list=[])
        ns=dict(torch=torch,F=F,List=List)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[reference],type_ignores=[])),str(source),'exec'),ns)
        ref=ns['Reference']();ref._crop=(2,0,4,4);ref._resize_hw=(58,87);ref.clipping_range=(.3,3.)
        edge=np.full((60,106),.3,np.float32);edge[:,53:]=3.
        frames=[np.zeros((60,106),np.float32),np.full((60,106),10,np.float32),edge,
                np.random.default_rng(7).uniform(-1,5,(60,106)).astype(np.float32)]
        for frame in frames:
            expected=ref._process_depth_images(torch.from_numpy(frame)[None].clamp(.3,3.))[0].numpy()
            np.testing.assert_array_equal(preprocess_depth(frame),expected)

    def test_publishes_current_sample_without_delay(self):
        pub=DepthPublisher.__new__(DepthPublisher);pub.socket=Mock()
        for stamp,value in [(1.,.3),(2.,3.)]:
            pub.publish(np.full((60,106),value,np.float32),stamp=stamp)
            packet=pub.socket.send.call_args.args[0]
            self.assertEqual(struct.unpack_from('<d',packet)[0],stamp)
            np.testing.assert_allclose(np.frombuffer(packet,np.float32,offset=8),-.5 if value==.3 else .5,atol=1e-6)

if __name__=='__main__':unittest.main()
