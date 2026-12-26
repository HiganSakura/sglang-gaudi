"""Tiled decode assembly and the preview image, with a stand-in VAE (torch on CPU, no weights, no card):
python -m unittest devtools/hpu/seedvr2/test_tiles.py. check_tiles.py compares against the real VAE."""

import io
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402
import seedvr2_hpu  # noqa: E402


class _Conv:
    memory = "state"


class _Runner:
    """vae_decode with the real one's shapes ([t', h, w, 16] -> [3, 4t'-3, 8h, 8w]); `local` decodes each latent
    cell on its own (so tiles must reproduce the whole frame), otherwise tile k decodes to the constant k."""

    def __init__(self, convs, local: bool):
        self.convs, self.local, self.calls = convs, local, []

    def vae_decode(self, latents):
        (z,) = latents
        self.calls.append((tuple(z.shape), [c.memory for c in self.convs]))
        for c in self.convs:
            c.memory = "state"
        t = 4 * z.shape[0] - 3
        x = z[..., :3].permute(3, 0, 1, 2)[:, :1].expand(3, t, *z.shape[1:3])
        x = x.repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)
        return [x if self.local else torch.full_like(x, float(len(self.calls) - 1))]


def _upscaler(local: bool) -> seedvr2_hpu.Upscaler:
    up = object.__new__(seedvr2_hpu.Upscaler)
    up._causal_convs = [_Conv(), _Conv()]
    up.runner = _Runner(up._causal_convs, local)
    return up


class TestTiledDecode(unittest.TestCase):
    def test_tiles_reassemble_the_frame_on_either_axis_and_both(self):
        torch.manual_seed(0)
        for shape, cut in (((3, 12, 100, 16), "w"), ((3, 100, 12, 16), "h"), ((3, 90, 100, 16), "hw")):
            for max_tile, overlap, margin in ((40, 16, 4), (64, 24, 8), (30, 10, 0)):
                latent = torch.randn(shape)

                def spans(axis, length):
                    return plan.tile_spans(length, max_tile, overlap) if axis in cut else ((0, length),)

                tiling = plan.DecodeTiling(spans("h", shape[1]), spans("w", shape[2]), margin)
                self.assertGreater(len(tiling.tiles()), 1)
                up = _upscaler(local=True)
                whole = up.decode(latent)
                tiled = up.decode(latent, tiling=tiling)
                self.assertEqual(tiled.shape, whole.shape)
                self.assertLess((tiled - whole).abs().max().item(), 1e-6, (cut, max_tile))

    def test_2d_weights_blend_a_constant_to_itself(self):
        # Every tile decodes to the same constant: the cross-faded frame is that constant everywhere (the 2-D
        # weights are a partition of unity, corners where four tiles meet included).
        up = _upscaler(local=True)
        up.runner.vae_decode = lambda latents: [torch.full((3, 4 * latents[0].shape[0] - 3, 8 * latents[0].shape[1],
                                                            8 * latents[0].shape[2]), 0.7)]
        tiling = plan.decode_tiling(3840, 2160)
        out = up.decode(torch.zeros(2, 270, 480, 16), tiling=tiling)
        self.assertEqual(tuple(out.shape), (3, 5, 2160, 3840))
        self.assertLess((out - 0.7).abs().max().item(), 1e-6)

    def test_each_tile_starts_with_no_causal_state_and_leaves_none(self):
        up = _upscaler(local=True)
        tiling = plan.DecodeTiling(((0, 50), (34, 90)), plan.tile_spans(100, 40, 16), 4)
        up._causal_convs[0].memory = None
        up._causal_convs[1].memory = None
        up.decode(torch.randn(3, 90, 100, 16), tiling=tiling)
        self.assertEqual(len(up.runner.calls), len(tiling.tiles()))
        for (shape, memory), ((hs, he), (ws, we)) in zip(up.runner.calls, tiling.tiles()):
            self.assertEqual(shape, (3, he - hs, we - ws, 16))
            self.assertEqual(memory, [None, None])
        self.assertEqual([c.memory for c in up._causal_convs], [None, None])

    def test_neighbours_cross_fade_linearly_between_the_margins(self):
        up = _upscaler(local=False)
        tiling = plan.DecodeTiling(((0, 2),), ((0, 60), (40, 100)), 4)
        row = up.decode(torch.zeros(2, 2, 100, 16), tiling=tiling)[0, 0, 0]
        self.assertEqual(row.shape[0], 800)
        self.assertTrue((row[: 44 * 8] == 0).all())  # tile 0 alone, through tile 1's margin
        self.assertTrue((row[56 * 8 :] == 1).all())  # tile 1 alone, from tile 0's margin on
        fade = row[44 * 8 : 56 * 8]
        self.assertTrue(torch.allclose(fade[1:] - fade[:-1], torch.full((95,), 1 / 96), atol=1e-6))

    def test_run_chunk_checkpoints_between_stages(self):
        up = _upscaler(local=True)
        up.device = torch.device("cpu")
        order = []
        up.encode = lambda video: order.append("encode") or torch.zeros(2, 4, 4, 16)
        up.dit = lambda latent: order.append("dit") or latent
        up.run_chunk(torch.zeros(3, 5, 32, 32), checkpoint=lambda: order.append("check"))
        self.assertEqual(order, ["encode", "check", "dit", "check"])

        class Stop(Exception):
            pass

        def stop():
            raise Stop

        order.clear()
        with self.assertRaises(Stop):
            up.run_chunk(torch.zeros(3, 5, 32, 32), checkpoint=stop)
        self.assertEqual(order, ["encode"])  # the DiT and the decode never ran


class TestPreview(unittest.TestCase):
    def test_preview_is_a_downscaled_jpeg_of_the_upscaled_frame(self):
        import server
        from PIL import Image

        sr = torch.zeros(3, 1440, 3360)
        sr[0] = 0.5  # reddish, where the reference is grey: only the upscaled frame's detail may show
        sr[:, :, 1680:] += 0.3
        ref = torch.full((3, 1440, 3360), 0.6)
        jpeg = server.preview_jpeg(sr, ref)
        self.assertEqual(jpeg[:2], b"\xff\xd8")
        image = Image.open(io.BytesIO(jpeg))
        self.assertEqual(image.size, (960, 411))  # (width, height): long edge PREVIEW_MAX_EDGE, aspect kept
        small = server.preview_jpeg(torch.zeros(3, 480, 640), torch.zeros(3, 480, 640))
        self.assertEqual(Image.open(io.BytesIO(small)).size, (640, 480))  # never enlarged


if __name__ == "__main__":
    unittest.main()
