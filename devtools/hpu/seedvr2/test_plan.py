"""Unit tests for plan.py (pure Python): python -m unittest devtools/hpu/seedvr2/test_plan.py"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402

# MiniMax-H3 output sizes (width, height) the server must take.
H3_SIZES = [(1344, 768), (768, 1344), (1024, 1024), (1152, 864), (864, 1152), (1568, 672), (672, 1568)]
# 1-15 s at 24 fps, H3's 4n+1-ish lengths and odd ones.
FRAME_COUNTS = [1, 2, 5, 24, 107, 124, 125, 243, 245, 362, 384]


class TestRequest(unittest.TestCase):
    def _body(self, **kw):
        body = {"model": "seedvr2-upscale", "input_video_url": "http://api.example:8080/v/a.mp4",
                "resolution": "1080p"}
        body.update(kw)
        return body

    def _code(self, body):
        with self.assertRaises(plan.RequestError) as cm:
            plan.parse_request(body)
        self.assertEqual(cm.exception.status, 400)
        return cm.exception.code

    def test_accepts_both_resolutions(self):
        for res in ("1080p", "2k", "4k"):
            self.assertEqual(plan.parse_request(self._body(resolution=res))[1], res)
        self.assertEqual(plan.RESOLUTIONS, {"1080p": 1080, "2k": 1440, "4k": 2160})  # the client contract

    def test_rejects(self):
        self.assertEqual(self._code([]), "invalid_request")
        self.assertEqual(self._code(self._body(model="seedvr2")), "invalid_model")
        self.assertEqual(self._code(self._body(resolution="8k")), "invalid_resolution")
        self.assertEqual(self._code(self._body(resolution=None)), "invalid_resolution")
        self.assertEqual(self._code(self._body(input_video_url=None)), "missing_input_video")
        self.assertEqual(self._code(self._body(input_video_url="")), "missing_input_video")
        self.assertEqual(self._code(self._body(input_video_url="file:///etc/passwd")), "invalid_input_video_url")
        self.assertEqual(self._code(self._body(input_video_url="http://")), "invalid_input_video_url")


class TestProbe(unittest.TestCase):
    def _info(self, duration="5.175000", streams=None):
        streams = streams if streams is not None else [{"codec_type": "video", "width": 1344, "height": 768},
                                                       {"codec_type": "audio"}]
        return {"format": {"duration": duration}, "streams": streams}

    def test_accepts_15s(self):
        self.assertEqual(plan.check_probe(self._info("15.083333")), (1344, 768, 15.083333))

    def test_rejects(self):
        for info, code in [(self._info("16.01"), "video_too_long"),
                           (self._info(streams=[{"codec_type": "audio"}]), "invalid_video"),
                           ({"format": {}, "streams": self._info()["streams"]}, "invalid_video"),
                           (self._info("0"), "invalid_video"),
                           (self._info("N/A"), "invalid_video")]:
            with self.assertRaises(plan.RequestError) as cm:
                plan.check_probe(info)
            self.assertEqual(cm.exception.code, code, info)


class TestOutputSize(unittest.TestCase):
    def test_short_edge_even_aspect(self):
        for w, h in H3_SIZES:
            for short in plan.RESOLUTIONS.values():
                ow, oh = plan.output_size(w, h, short)
                self.assertEqual(min(ow, oh), short)
                self.assertEqual((ow % 2, oh % 2), (0, 0))
                self.assertLess(abs(ow / oh - w / h), 2 / short)

    def test_known(self):
        self.assertEqual(plan.output_size(1344, 768, 1080), (1890, 1080))
        self.assertEqual(plan.output_size(768, 1344, 1440), (1440, 2520))
        self.assertEqual(plan.output_size(1568, 672, 1080), (2520, 1080))


class TestChunkPlan(unittest.TestCase):
    def _check(self, t, w, h):
        cap = plan.max_chunk_frames(w, h)
        ranges = plan.plan_ranges(t, w, h)
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], t)
        lengths = {e - s for s, e in ranges}
        self.assertEqual(len(lengths), 1, ranges)  # one chunk shape per job
        for s, e in ranges:
            padded = (e - s) + (-(e - s - 1)) % 4  # upscale.pad_4n1
            latent = (padded - 1) // 4 + 1
            self.assertLessEqual(latent * plan.tokens_per_latent_frame(w, h), plan.CHUNK_TOKEN_BUDGET)
            self.assertLessEqual(padded, cap)
        for (s0, e0), (s1, e1) in zip(ranges, ranges[1:]):
            self.assertGreaterEqual(e0 - s1, plan.OVERLAP_FRAMES)
            self.assertGreater(s1, s0)
        if len(ranges) > 1:  # fewest chunks: one fewer cannot cover t with the overlap
            self.assertTrue(all((e - s - 1) % 4 == 0 for s, e in ranges))
            self.assertLess((len(ranges) - 1) * (cap - plan.OVERLAP_FRAMES) + plan.OVERLAP_FRAMES, t)

    def test_all_h3_sizes_and_lengths(self):
        for w, h in H3_SIZES:
            for short in plan.RESOLUTIONS.values():
                ow, oh = plan.output_size(w, h, short)
                for t in FRAME_COUNTS:
                    with self.subTest(size=(ow, oh), t=t):
                        self._check(t, ow, oh)

    def test_short_clip_is_one_range(self):
        cap = plan.max_chunk_frames(1890, 1080)
        self.assertEqual(plan.plan_ranges(cap, 1890, 1080), [(0, cap)])
        self.assertEqual(len(plan.plan_ranges(cap + 1, 1890, 1080)), 2)

    def test_4k_chunk_frames(self):
        self.assertEqual(plan.max_chunk_frames(3840, 2160), 25)  # 7 latent frames of 135 x 240 tokens
        self.assertEqual(plan.max_chunk_frames(3780, 2160), 29)  # H3's 1344x768 at 4k: 8 latent frames of 135 x 237
        self.assertEqual(plan.max_chunk_frames(5040, 2160), 21)  # 21:9, the widest H3 ratio
        self.assertEqual(plan.output_size(1280, 720, 2160), (3840, 2160))

    def test_cap_is_4n1(self):
        for w, h in [(1890, 1080), (2520, 1440), (3360, 1440)]:
            cap = plan.max_chunk_frames(w, h)
            self.assertEqual((cap - 1) % 4, 0)
            self.assertGreater(plan.tokens_per_latent_frame(w, h) * ((cap - 1) // 4 + 2), plan.CHUNK_TOKEN_BUDGET)

    def test_too_large_output_rejected(self):
        with self.assertRaises(plan.RequestError) as cm:
            plan.max_chunk_frames(8192, 4320)
        self.assertEqual(cm.exception.code, "output_too_large")


class TestDecodeTiling(unittest.TestCase):
    def test_only_frames_above_the_proven_area_are_tiled(self):
        for w, h in H3_SIZES:
            ow, oh = plan.output_size(w, h, 1080)
            self.assertIsNone(plan.decode_tiling(ow, oh), (ow, oh))
        tiled = {}
        for w, h in H3_SIZES:
            ow, oh = plan.output_size(w, h, 1440)
            tiled[(ow, oh)] = plan.decode_tiling(ow, oh)
        self.assertEqual({k for k, v in tiled.items() if v is not None}, {(3360, 1440), (1440, 3360)})
        self.assertEqual(tiled[(3360, 1440)], plan.DecodeTiling(((0, 180),), ((0, 226), (194, 420)), plan.DECODE_TILE_MARGIN))
        self.assertEqual(tiled[(1440, 3360)], plan.DecodeTiling(((0, 226), (194, 420)), ((0, 180),), plan.DECODE_TILE_MARGIN))

    def test_4k_cuts_both_edges(self):
        t = plan.decode_tiling(3840, 2160)
        self.assertEqual(t, plan.DecodeTiling(((0, 151), (119, 270)), ((0, 256), (224, 480)), plan.DECODE_TILE_MARGIN))
        self.assertEqual(len(t.tiles()), 4)
        for w, h in H3_SIZES:
            ow, oh = plan.output_size(w, h, 2160)
            t = plan.decode_tiling(ow, oh)
            pw, ph = -(-ow // 16) * 16, -(-oh // 16) * 16
            self.assertGreater(len(t.tiles()), 1, (ow, oh))
            for axis, length in ((t.h, ph // plan.VAE_SCALE), (t.w, pw // plan.VAE_SCALE)):
                self.assertEqual(axis[0][0], 0)
                self.assertEqual(axis[-1][1], length)  # the grid covers the frame exactly
                for (s0, e0), (s1, _) in zip(axis, axis[1:]):
                    self.assertGreaterEqual(e0 - s1, plan.DECODE_TILE_OVERLAP)
            for (hs, he), (ws, we) in t.tiles():
                self.assertLessEqual((he - hs) * (we - ws) * plan.VAE_SCALE ** 2, plan.DECODE_WHOLE_MAX_PIXELS, (ow, oh))

    def test_2d_weights_are_a_partition_of_unity(self):
        t = plan.decode_tiling(3840, 2160)
        hw = plan.tile_weights(t.h, t.margin)
        ww = plan.tile_weights(t.w, t.margin)
        total = [[0.0] * (480 * 8) for _ in range(270 * 8)]
        for (hs, _), wh in zip(t.h, hw):
            for (ws, _), wv in zip(t.w, ww):
                for i, a in enumerate(wh):
                    row = total[hs * 8 + i]
                    for j, b in enumerate(wv):
                        row[ws * 8 + j] += a * b
        self.assertTrue(all(abs(v - 1.0) < 1e-9 for row in total for v in row))

    def test_spans_cover_with_overlap_and_fit(self):
        for length in list(range(1, 1200, 7)) + [320, 321, 420, 608, 609]:
            spans = plan.tile_spans(length)
            self.assertEqual((spans[0][0], spans[-1][1]), (0, length))
            self.assertEqual(len({e - s for s, e in spans}), 1)
            self.assertLessEqual(spans[0][1], plan.DECODE_TILE_MAX)
            for (s0, e0), (s1, _) in zip(spans, spans[1:]):
                self.assertGreater(s1, s0)
                self.assertGreaterEqual(e0 - s1, plan.DECODE_TILE_OVERLAP)
            for (_, e0), (s2, _) in zip(spans, spans[2:]):
                self.assertLessEqual(e0, s2)  # at most two tiles share a cell
        self.assertEqual(plan.tile_spans(320), ((0, 320),))
        self.assertEqual(len(plan.tile_spans(321)), 2)

    def test_tile_never_exceeds_a_frame_decoded_whole(self):
        for long_px in range(2576, 8192, 16):
            t = plan.decode_tiling(long_px, 1440)
            for (hs, he), (ws, we) in t.tiles():
                self.assertLessEqual((he - hs) * (we - ws) * plan.VAE_SCALE ** 2, plan.DECODE_WHOLE_MAX_PIXELS)

    def test_weights_are_a_partition_of_unity(self):
        for length, max_tile, overlap, margin in [(420, 320, 32, 8), (128, 80, 32, 8), (1000, 320, 32, 8),
                                                  (64, 40, 16, 0), (50, 30, 10, 4)]:
            spans = plan.tile_spans(length, max_tile, overlap)
            weights = plan.tile_weights(spans, margin)
            total = [0.0] * (length * plan.VAE_SCALE)
            for (s, e), w in zip(spans, weights):
                self.assertEqual(len(w), (e - s) * plan.VAE_SCALE)
                self.assertTrue(all(0.0 <= v <= 1.0 for v in w))
                for i, v in enumerate(w):
                    total[s * plan.VAE_SCALE + i] += v
            self.assertTrue(all(abs(v - 1.0) < 1e-12 for v in total), (length, max_tile))
            cut = margin * plan.VAE_SCALE  # the cells next to a cut edge carry no weight
            for i, w in enumerate(weights):
                if i > 0 and cut:
                    self.assertEqual(set(w[:cut]), {0.0})
                if i + 1 < len(weights) and cut:
                    self.assertEqual(set(w[-cut:]), {0.0})
            self.assertEqual(weights[0][0], 1.0)  # frame borders belong to their tile alone
            self.assertEqual(weights[-1][-1], 1.0)

    def test_fade_is_linear_and_symmetric(self):
        w0, w1 = plan.tile_weights(((0, 226), (194, 420)), 8)
        fade = w1[8 * 8 : 24 * 8]
        steps = {round(b - a, 12) for a, b in zip(fade, fade[1:])}
        self.assertEqual(steps, {round(1 / 128, 12)})
        self.assertEqual(fade, [1.0 - v for v in reversed(fade)])
        self.assertEqual(w0[194 * 8 :], [1.0 - v for v in w1[: 32 * 8]])

    def test_overlap_too_small_for_the_margins_is_an_error(self):
        with self.assertRaises(ValueError):
            plan.tile_weights(((0, 40), (30, 70)), 5)


if __name__ == "__main__":
    unittest.main()
