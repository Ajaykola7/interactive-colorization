import argparse
import contextlib
import io
import json
import math
import os
import tempfile
import threading
import unittest
import unittest.mock
import urllib.error
import urllib.request

import numpy as np
import torch
from PIL import Image

import app
import run
from colorize import checkpoint, metrics
from colorize.bins import ColorBins, rebalancing_weights
from colorize.color import delta_e_2000, lab_to_rgb, rgb_to_lab
from colorize.hints import AB_SCALE, random_hints, training_counts, user_hints
from colorize.model import Colorizer, PlainNet
from colorize.photo import Painter, guided_upsample, small_size

WEIGHTS = os.path.join(app.HERE, "weights", "ours.pt")


def color(*values):
    return torch.tensor(values, dtype=torch.float64).view(3, 1, 1)


class Color(unittest.TestCase):
    def test_known_colors(self):
        for rgb, lab in (((1, 0, 0), (53.24, 80.09, 67.20)), ((0, 1, 0), (87.73, -86.18, 83.18)), ((0, 0, 1), (32.30, 79.19, -107.86)),
                         ((1, 1, 1), (100, 0, 0)), ((0, 0, 0), (0, 0, 0)), ((0.5, 0.5, 0.5), (53.39, 0, 0))):
            np.testing.assert_allclose(rgb_to_lab(color(*rgb)).flatten(), lab, atol=0.02)

    def test_there_and_back(self):
        rgb = torch.rand(4, 3, 32, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        np.testing.assert_allclose(lab_to_rgb(rgb_to_lab(rgb)), rgb, atol=1e-6)

    def test_published_ciede2000_pairs(self):
        """Test data from Sharma, Wu and Dalal (2005), chosen there to catch common mistakes."""
        for one, two, expected in (
                ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425), ((50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
                ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0000), ((50, 0, 0), (50, -1, 2), 2.3669),
                ((50, 2.49, -0.001), (50, -2.49, 0.0009), 7.1792), ((50, 2.49, -0.001), (50, -2.49, 0.0011), 7.2195),
                ((50, -0.001, 2.49), (50, 0.0009, -2.49), 4.8045), ((50, 2.5, 0), (50, 0, -2.5), 4.3065),
                ((50, 2.5, 0), (73, 25, -18), 27.1492), ((50, 2.5, 0), (61, -5, 29), 22.8977), ((50, 2.5, 0), (56, -27, -3), 31.9030),
                ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644), ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
                ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146), ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082)):
            self.assertAlmostEqual(delta_e_2000(color(*one), color(*two)).item(), expected, places=4)
            self.assertAlmostEqual(delta_e_2000(color(*two), color(*one)).item(), expected, places=4)


class Bins(unittest.TestCase):
    bins = ColorBins()

    def test_encode_then_decode(self):
        """Spreading a colour over its neighbours and averaging again must give the colour back."""
        rgb = torch.rand(1, 3, 40, 40, generator=torch.Generator().manual_seed(0))
        ab = rgb_to_lab(rgb)[:, 1:]
        index, weight = self.bins.encode(ab)
        np.testing.assert_allclose(weight.sum(1), 1, atol=1e-5)
        back = (self.bins.centers[index] * weight.unsqueeze(-1)).sum(1).permute(0, 3, 1, 2)
        self.assertLess((back - ab).abs().mean().item(), 2.5)

    def test_nearer_bins_count_for_more(self):
        index, weight = self.bins.encode(torch.tensor([10.0, 20.0]).view(1, 2, 1, 1))           # exactly on a bin
        share = dict(zip((tuple(c) for c in self.bins.centers[index[0, :, 0, 0]].tolist()), weight[0, :, 0, 0].tolist()))
        self.assertAlmostEqual(share[10.0, 20.0], 1 / (1 + 4 * math.exp(-2)), places=5)        # its four neighbours are 10 away, with sigma 5
        self.assertAlmostEqual(share[20.0, 20.0], math.exp(-2) / (1 + 4 * math.exp(-2)), places=5)

    def test_decoding(self):
        logits = torch.full((1, len(self.bins), 1, 1), -20.0)
        logits[0, 7], logits[0, 100] = 3.0, 1.0
        self.assertLess((self.bins.decode(logits, 0.05)[0, :, 0, 0] - self.bins.centers[7]).abs().max().item(), 1e-3)          # cold: the winner
        p = math.exp(3) / (math.exp(3) + math.exp(1))
        np.testing.assert_allclose(self.bins.decode(logits, 1.0)[0, :, 0, 0], p * self.bins.centers[7] + (1 - p) * self.bins.centers[100], atol=1e-3)
        self.assertRaises(ValueError, self.bins.decode, logits, 0.0)

    def test_suggestions_are_distinct_and_add_up(self):
        logits = 3 * torch.randn(1, len(self.bins), 4, 4, generator=torch.Generator().manual_seed(1))
        found = self.bins.suggest(logits, 2, 1, count=5)
        self.assertEqual(len(found), 5)
        shares = [share for _, _, share in found]
        self.assertLessEqual(sum(shares), 1 + 1e-6)
        for i, one in enumerate(found):
            for other in found[:i]:
                self.assertGreaterEqual(math.dist(one[:2], other[:2]), 18.0)
        sure = torch.full((1, len(self.bins), 1, 1), -50.0)
        sure[0, 5] = 50.0
        self.assertEqual(len(self.bins.suggest(sure, 0, 0)), 1)                             # no padding with impossible colours

    def test_rebalancing(self):
        weight = rebalancing_weights(torch.tensor([90.0, 9.0, 1.0]))
        self.assertGreater(weight[2], weight[0])
        self.assertAlmostEqual((weight * torch.tensor([0.9, 0.09, 0.01])).sum().item(), 1.0, places=5)


class Hints(unittest.TestCase):
    def test_simulated_hints_tell_the_truth(self):
        ab = torch.zeros(2, 2, 16, 16)
        ab[:, 0] = 40.0
        ab[:, 1] = -20.0
        hints = random_hints(ab, torch.tensor([0, 3]), 2, torch.Generator().manual_seed(0))
        self.assertEqual(hints[0].abs().sum().item(), 0.0)
        inside = hints[1, 2] == 1
        self.assertTrue(0 < inside.sum() <= 75)
        np.testing.assert_allclose(hints[1, 0][inside] * AB_SCALE, 40, rtol=1e-5)
        self.assertEqual(hints[1, :, ~inside].abs().sum().item(), 0.0)

    def test_counts(self):
        counts = training_counts(20000, torch.Generator().manual_seed(0))
        self.assertAlmostEqual((counts == 0).float().mean().item(), 0.35, delta=0.02)
        self.assertEqual(counts.max().item(), 40)

    def test_a_click_lands_where_it_should(self):
        hints = user_hints([(0.75, 0.25, 55.0, -11.0)], 32, 64, radius=1)
        rows, cols = torch.nonzero(hints[0, 2], as_tuple=True)
        self.assertEqual((rows.min(), rows.max(), cols.min(), cols.max()), (7, 9, 47, 49))
        self.assertAlmostEqual(hints[0, 0, 8, 48].item(), 0.5)
        self.assertEqual(user_hints([(1.0, 1.0, 0, 0)], 8, 8)[0, 2].sum().item(), 4)           # corner
        self.assertRaises(ValueError, user_hints, [(1.2, 0.5, 0, 0)], 8, 8)


class Metrics(unittest.TestCase):
    def test_psnr(self):
        image = torch.full((1, 3, 16, 16), 0.5)
        self.assertAlmostEqual(metrics.psnr(image + 0.1, image).item(), 20.0, places=4)
        self.assertAlmostEqual(metrics.psnr(image, image).item(), 100.0, places=4)

    def test_the_wrong_peak_value_flatters_by_48_db(self):
        """Images in [0, 1] scored as if they were 0 to 255. Any result near 56 dB on this task deserves a second look."""
        g = torch.Generator().manual_seed(0)
        a, b = torch.rand(1, 3, 16, 16, generator=g), torch.rand(1, 3, 16, 16, generator=g)
        wrong = 10 * torch.log10(255.0 ** 2 / ((a - b) ** 2).mean())
        self.assertAlmostEqual((wrong - metrics.psnr(a, b)[0]).item(), 48.13, places=2)
        self.assertRaises(ValueError, metrics.psnr, 255 * a, 255 * b)

    def test_ssim(self):
        g = torch.Generator().manual_seed(0)
        image = torch.rand(2, 3, 32, 32, generator=g)
        np.testing.assert_allclose(metrics.ssim(image, image), 1, atol=1e-5)
        self.assertLess(metrics.ssim(image, torch.rand(2, 3, 32, 32, generator=g)).max().item(), 0.3)
        flat = torch.full((1, 3, 16, 16), 0.5, dtype=torch.float64)                        # with flat images only the brightness term is left
        self.assertAlmostEqual(metrics.ssim(flat, 0.8 * flat).item(), (2 * 0.5 * 0.4 + 1e-4) / (0.25 + 0.16 + 1e-4), places=5)

    def test_colorfulness(self):
        self.assertAlmostEqual(metrics.colorfulness(torch.full((1, 3, 8, 8), 0.3)).item(), 0.0, places=4)
        red = torch.zeros(1, 3, 8, 8)
        red[:, 0] = 1.0
        self.assertAlmostEqual(metrics.colorfulness(red).item(), 0.3 * math.hypot(255, 127.5), places=2)

    def test_interval(self):
        values = torch.randn(4000, generator=torch.Generator().manual_seed(0)) + 5
        mean, low, high = metrics.bootstrap_interval(values)
        self.assertTrue(low < mean < high)
        self.assertAlmostEqual(high - low, 2 * 1.96 / math.sqrt(4000), delta=0.01)


class Models(unittest.TestCase):
    def test_shapes_and_limits(self):
        for model, channels in ((Colorizer(7), 7), (PlainNet(True), 2), (PlainNet(False), 2)):
            self.assertEqual(model(torch.rand(2, 1, 32, 48) * 100).shape, (2, channels, 32, 48))
        self.assertRaises(ValueError, Colorizer(7), torch.zeros(1, 1, 30, 32))

    def test_baselines(self):
        """The same small network with and without the shortcuts that make it a U-Net."""
        torch.manual_seed(0)
        one, two = 100 * torch.rand(1, 1, 16, 16), 100 * torch.rand(1, 1, 16, 16)
        for skips in (False, True):
            model = PlainNet(skips, width=8).eval()
            with torch.no_grad():
                for layer in model.widen:                         # cut the way through the middle: only shortcuts can still tell the images apart
                    layer.weight.zero_()
                self.assertEqual(torch.equal(model(one), model(two)), not skips)
                model.head.bias.copy_(torch.tensor([50.0, -50.0]))
                np.testing.assert_allclose(model(one)[0, :, 8, 8], (110, -110), atol=0.01)          # the full range of a and b can be reached

    def test_large_statistics_survive_saving(self):
        """In half precision anything above 65504 becomes infinity, and the model then paints everything one colour."""
        torch.manual_seed(0)
        model, bins = Colorizer(5, widths=(8, 16)), ColorBins(torch.tensor([[0.0, 0], [50, 0], [0, 50], [-50, 0], [0, -50]]))
        with torch.no_grad():
            model.head[0].running_var.fill_(5e5)
            model.head[2].weight *= 100
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "m.pt")
            checkpoint.save(path, "colorizer", model, bins, torch.ones(5))
            lightness = 100 * torch.rand(1, 1, 16, 16)
            expected, _ = checkpoint.Predictor(model, bins)(lightness)
            got, _ = checkpoint.Predictor.load(path)(lightness)
            self.assertGreater(got.std().item(), 0.1)
            np.testing.assert_allclose(got, expected, atol=0.2)
            with torch.no_grad():
                model.head[2].weight[0, 0] = 1e6                                            # too large for half precision
            self.assertRaises(ValueError, checkpoint.save, path, "colorizer", model, bins)

    def test_vividness_takes_back_the_lean(self):
        """If training counted a colour 9 times over, the model's 50:50 really means 1 in 10."""
        predictor = checkpoint.Predictor(torch.nn.Identity(), ColorBins(), rarity=torch.tensor([1.0, 9.0]))
        honest = torch.softmax(predictor.tempered(torch.zeros(1, 2, 1, 1), 0.0), 1).flatten()
        np.testing.assert_allclose(honest, (0.9, 0.1), atol=1e-6)
        np.testing.assert_allclose(predictor.tempered(torch.zeros(1, 2, 1, 1), 1.0), 0)


class Photos(unittest.TestCase):
    def test_upsampling_keeps_colour_inside_the_edges(self):
        """Left half dark and red, right half bright and blue: the colours must not bleed into each other."""
        lightness = torch.full((1, 1, 256, 256), 30.0)
        lightness[..., 131:] = 80.0
        ab = torch.zeros(1, 2, 256, 256)
        ab[:, 0, :, :131], ab[:, 1, :, 131:] = 60.0, -60.0
        shrink = lambda x: torch.nn.functional.interpolate(x, size=(64, 64), mode="bilinear", antialias=True)               # noqa: E731
        guided = guided_upsample(shrink(ab), shrink(lightness), lightness)
        plain = torch.nn.functional.interpolate(shrink(ab), size=(256, 256), mode="bilinear")
        self.assertLess((guided - ab).abs().mean().item(), 0.35 * (plain - ab).abs().mean().item())

    def test_sizes(self):
        self.assertEqual(small_size(480, 640, 64, 8), (64, 88))
        self.assertEqual(small_size(5000, 100, 64, 8), (192, 64))                           # extreme panoramas are capped
        painter = Painter(checkpoint.Predictor.load(WEIGHTS))
        for shape in ((97, 131, 3), (40, 300), (8, 8, 3)):
            photo = np.random.default_rng(0).integers(0, 255, shape, np.uint8)
            self.assertEqual(painter.colorize(photo).shape, (*shape[:2], 3))
        self.assertRaises(ValueError, painter.colorize, np.zeros((64, 64, 3)))
        self.assertRaises(ValueError, painter.colorize, np.zeros((4, 64, 3), np.uint8))

    def test_suggestions_are_for_the_spot_that_was_clicked(self):
        class TwoSides:                                           # sure of one colour on the left and of another on the right
            bins = ColorBins()

            def __call__(self, small, hints=None, vividness=None):
                logits = torch.zeros(1, len(self.bins), *small.shape[-2:])
                logits[:, 5, :, :small.shape[-1] // 2] = logits[:, 200, :, small.shape[-1] // 2:] = 50.0
                return None, logits

        painter, photo = Painter(TwoSides()), np.zeros((64, 128, 3), np.uint8)
        for x, y, index in ((0.1, 0.9, 5), (0.9, 0.1, 200), (1.0, 1.0, 200)):
            (a, b, share), = painter.suggest(photo, x, y)
            self.assertEqual([a, b], TwoSides.bins.centers[index].tolist())

    def test_command_line(self):
        x, y, a, b = run.parse_hint("0.75,0.12,#ff0000")
        np.testing.assert_allclose((x, y, a, b), (0.75, 0.12, 80.09, 67.20), atol=0.02)
        for bad in ("0.5,0.5", "0.5,0.5,red", "1.5,0.5,#ff0000", "a,0.5,#ff0000"):
            self.assertRaises(argparse.ArgumentTypeError, run.parse_hint, bad)
        with tempfile.TemporaryDirectory() as folder:
            photo, out = os.path.join(folder, "grey.png"), os.path.join(folder, "grey_color.png")
            Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 60), np.uint8)).save(photo)
            with unittest.mock.patch("sys.argv", ["run.py", photo, "--hint", "0.5,0.5,#b03020"]), contextlib.redirect_stdout(io.StringIO()):
                run.main()
            with Image.open(out) as image:
                self.assertEqual((image.size, image.mode), ((60, 40), "RGB"))
            with unittest.mock.patch("sys.argv", ["run.py", photo, "--out", photo]):
                self.assertRaises(SystemExit, run.main)

    def test_the_released_model(self):
        painter = Painter(checkpoint.Predictor.load(WEIGHTS))
        with Image.open(os.path.join(app.HERE, "samples", "temple.jpg")) as image:
            photo = np.array(image)
        gray = app.Studio.gray(photo)
        lab = lambda x: rgb_to_lab(torch.from_numpy(x.copy()).permute(2, 0, 1).float() / 255)                               # noqa: E731
        out = painter.colorize(photo)
        np.testing.assert_array_equal(out, painter.colorize(photo))
        self.assertLess(np.abs(painter.colorize(gray).astype(int) - out).mean(), 1.0)       # it never looks at the original colours
        self.assertLess((lab(out)[0] - lab(photo)[0]).abs().mean().item(), 1.0)             # and leaves the lightness alone
        self.assertGreater(lab(out)[1:].std().item(), 4)                                    # more than one colour

        a, b = -5.0, -25.0                                                                  # a blue sky, please
        hinted = lab(painter.colorize(photo, [(0.75, 0.12, a, b)]))
        sky = hinted[1:, 20:90, 400:560].mean((1, 2))
        before = lab(out)[1:, 20:90, 400:560].mean((1, 2))
        self.assertLess(sky[1].item(), -5)
        self.assertLess(sky[1].item(), before[1].item() - 5)

        vivid, careful = (metrics.colorfulness(torch.from_numpy(painter.colorize(photo, vividness=v)).permute(2, 0, 1)[None] / 255.0).item() for v in (1.0, 0.0))
        self.assertGreater(vivid, 1.3 * careful)


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = app.serve(0)
        cls.url = "http://127.0.0.1:%d" % cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        with open(os.path.join(app.HERE, "samples", "dahlia.jpg"), "rb") as f:
            cls.photo = f.read()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def ask(self, path, body=None, **headers):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, body, headers)
        try:
            with urllib.request.urlopen(request) as reply:
                return reply.status, reply.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read()

    def test_a_whole_session(self):
        self.assertIn(b"<title>", self.ask("/")[1])
        status, body = self.ask("/open", self.photo)
        opened = json.loads(body)
        self.assertEqual((status, opened["width"], opened["height"]), (200, 640, 427))
        status, body = self.ask("/suggest", {"id": opened["id"], "x": 0.48, "y": 0.5, "hints": []})
        colors = json.loads(body)["colors"]
        self.assertTrue(1 <= len(colors) <= 6)
        self.assertRegex(colors[0], "^#[0-9a-f]{6}$")
        pictures = []
        for request in ({}, {"hints": [{"x": 0.1, "y": 0.4, "color": "#0f4a45"}]}, {"gray": True}, {"vividness": 0.0}, {"vividness": 1.0}):
            status, body = self.ask("/paint", {"id": opened["id"], **request})
            self.assertEqual(status, 200)
            with Image.open(io.BytesIO(body)) as image:
                pictures.append(np.array(image).astype(int))
        self.assertEqual(pictures[0].shape, (427, 640, 3))
        self.assertGreater(np.abs(pictures[0] - pictures[1]).mean(), 3)
        self.assertEqual(np.ptp(pictures[2], axis=2).max(), 0)
        self.assertGreater(np.ptp(pictures[4], axis=2).mean(), 1.2 * np.ptp(pictures[3], axis=2).mean())

    def test_bad_requests_get_an_explanation(self):
        key = json.loads(self.ask("/open", self.photo)[1])["id"]
        for path, body in (("/open", b"not an image"), ("/paint", b"{"), ("/paint", [1]), ("/paint", {"id": "x"}), ("/paint", {"id": key, "vividness": 7}),
                           ("/paint", {"id": key, "hints": [{"x": 2, "y": 0, "color": "#ffffff"}]}), ("/paint", {"id": key, "hints": [{"x": 0, "y": 0, "color": "red"}]}),
                           ("/paint", {"id": key, "hints": "all"}), ("/suggest", {"id": key}), ("/suggest", {"id": key, "x": float("nan"), "y": 0}),
                           ("/paint", b"[" * 60000)):
            status, reply = self.ask(path, body)
            self.assertEqual(status, 400, (path, body))
            self.assertIn("error", json.loads(reply))
        self.assertEqual(self.ask("/../app.py")[0], 404)
        self.assertEqual(self.ask("/samples/../app.py")[0], 404)
        self.assertEqual(self.ask("/nothing", {})[0], 404)

    def test_other_websites_are_kept_out(self):
        self.assertEqual(self.ask("/open", self.photo, Origin="https://example.com")[0], 403)
        self.assertEqual(self.ask("/", Host="example.com")[0], 403)
        self.assertEqual(self.ask("/open", self.photo, Origin=self.url)[0], 200)

    def test_files_that_are_too_large(self):
        status, reply = self.ask("/open", bytes(app.LARGEST_UPLOAD + 1))
        self.assertEqual(status, 413)
        self.assertIn("30 MB", json.loads(reply)["error"])

    def test_images_with_too_many_pixels(self):
        # Pillow alone refuses only above twice MAX_IMAGE_PIXELS; between one and two times it just warns.
        for side in (40, 50):                                     # 1.6 and 2.5 times a limit of 1,000 pixels
            png = io.BytesIO()
            Image.new("RGB", (side, side)).save(png, "PNG")
            with unittest.mock.patch.object(Image, "MAX_IMAGE_PIXELS", 1000):
                status, reply = self.ask("/open", png.getvalue())
            self.assertEqual(status, 400, side)
            self.assertIn("too many pixels", json.loads(reply)["error"])

    def test_only_a_few_photos_are_kept(self):
        first = json.loads(self.ask("/open", self.photo)[1])["id"]
        for _ in range(app.KEEP):
            self.ask("/open", self.photo)
        self.assertEqual(self.ask("/paint", {"id": first})[0], 400)


if __name__ == "__main__":
    unittest.main()
