import http.client
import json
import threading
import unittest

import app


def req(images, w=2, h=2, t=128):
    return {"w": w, "h": h, "threshold": t, "images": images}


class Scores(unittest.TestCase):
    def test_empty_rules(self):
        self.assertEqual(app.scores(0, 0, 0), (1.0, 1.0, "both_empty"))
        self.assertEqual(app.scores(0, 3, 0), (0.0, 0.0, "gt_empty_fp"))
        self.assertEqual(app.scores(0, 0, 2), (0.0, 0.0, "pred_empty"))

    def test_known_counts(self):
        r = app.evaluate(req([{"gt": "1100", "prob": [255, 0, 255, 0]}]))["per_image"][0]
        self.assertEqual((r["tp"], r["fp"], r["fn"], r["tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(r["iou"], 1 / 3)
        self.assertAlmostEqual(r["dice"], 0.5)

    def test_micro_differs_from_macro(self):
        imgs = [{"gt": "1111", "prob": [255] * 4}, {"gt": "1000", "prob": [0] * 4}]
        r = app.evaluate(req(imgs))
        self.assertAlmostEqual(r["micro"]["iou"], 4 / 5)
        self.assertAlmostEqual(r["macro"]["iou"], 0.5)

    def test_sweep_matches_bruteforce(self):
        d = app.demo_images(3, n=4, w=8, h=8)
        r = app.evaluate({"w": 8, "h": 8, "threshold": 100, "images": d["images"]})
        for t in (0, 1, 77, 128, 255):
            tp = fp = fn = 0
            for im in d["images"]:
                for g, p in zip(im["gt"], im["prob"]):
                    pr = p >= t
                    tp += g == "1" and pr
                    fp += g == "0" and pr
                    fn += g == "1" and not pr
            self.assertAlmostEqual(r["sweep"]["iou"][t], app.scores(tp, fp, fn)[0], places=4)


class Baselines(unittest.TestCase):
    def setUp(self):
        self.imgs = app.demo_images(11)["images"]
        self.pos = sum(i["gt"].count("1") for i in self.imgs)
        self.total = sum(len(i["gt"]) for i in self.imgs)

    def run_with(self, prob_fn, t):
        imgs = [{"name": i["name"], "gt": i["gt"], "prob": prob_fn(i)} for i in self.imgs]
        return app.evaluate({"w": 24, "h": 24, "threshold": t, "images": imgs})

    def test_all_background_scores_zero(self):
        self.assertGreater(self.pos, 0)
        self.assertEqual(self.run_with(lambda i: [0] * 576, 1)["micro"]["iou"], 0.0)

    def test_all_foreground_equals_prevalence(self):
        r = self.run_with(lambda i: [255] * 576, 0)
        self.assertAlmostEqual(r["micro"]["iou"], self.pos / self.total)

    def test_oracle_is_perfect(self):
        r = self.run_with(lambda i: [255 if c == "1" else 0 for c in i["gt"]], 128)
        self.assertEqual(r["micro"]["iou"], 1.0)

    def test_synthetic_sweep_at_least_trivial_baseline(self):
        r = app.evaluate({"w": 24, "h": 24, "threshold": 128, "images": self.imgs})
        self.assertGreaterEqual(max(r["sweep"]["iou"]), r["sweep"]["iou"][0])
        self.assertTrue(0.0 <= r["micro"]["iou"] <= 1.0)


class Determinism(unittest.TestCase):
    def test_seeded(self):
        self.assertEqual(app.demo_images(5), app.demo_images(5))
        self.assertNotEqual(app.demo_images(5), app.demo_images(6))

    def test_server_side_synthesis_repeatable(self):
        a = app.evaluate(req([{"gt": "1100", "seed": 4}]))
        b = app.evaluate(req([{"gt": "1100", "seed": 4}]))
        self.assertEqual(a["per_image"][0]["prob"], b["per_image"][0]["prob"])


class Validation(unittest.TestCase):
    def bad(self, d):
        with self.assertRaises(ValueError):
            app.evaluate(d)

    def test_errors(self):
        ok = {"gt": "1100", "prob": [0, 0, 0, 0]}
        self.bad([])
        self.bad(req([ok], w=0))
        self.bad(req([ok], w=True))
        self.bad(req([ok], w=99))
        self.bad(req([ok], t=256))
        self.bad(req([]))
        self.bad(req([ok] * (app.MAXN + 1)))
        self.bad(req([{"gt": "11x0"}]))
        self.bad(req([{"gt": "110"}]))
        self.bad(req([{"gt": "1100", "prob": [0, 0, 0, 300]}]))
        self.bad(req([{"gt": "1100", "prob": [0, 0, 0]}]))
        self.bad(req([{"gt": "1100", "seed": -1}]))
        self.bad(req([{"gt": "1100", "name": ""}]))
        self.bad(req(["nope"]))

    def test_empty_masks_accepted(self):
        r = app.evaluate(req([{"gt": "0000", "prob": [0, 0, 0, 0]}]))
        self.assertEqual(r["per_image"][0]["flag"], "both_empty")
        self.assertEqual(r["micro"]["iou"], 1.0)


class Http(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = app.make_server(0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request(method, path, body, headers or {})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def test_bound_to_loopback(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")

    def test_page_and_demo(self):
        s, b = self.call("GET", "/")
        self.assertEqual(s, 200)
        self.assertIn(b'id="demoRun"', b)
        self.assertIn(b'id="resultSummary"', b)
        self.assertEqual(self.call("GET", "/api/demo?seed=abc")[0], 400)
        self.assertEqual(self.call("GET", "/etc/passwd")[0], 404)

    def test_post_paths(self):
        h = {"Content-Type": "application/json"}
        good = json.dumps(req([{"gt": "1100", "seed": 1}]))
        self.assertEqual(self.call("POST", "/api/evaluate", good, h)[0], 200)
        self.assertEqual(self.call("POST", "/api/evaluate", "{bad", h)[0], 400)
        self.assertEqual(self.call("POST", "/api/evaluate", good, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.call("POST", "/api/evaluate", good, {**h, "Host": "evil.test"})[0], 403)
        self.assertEqual(self.call("POST", "/api/evaluate", good, {**h, "Origin": "http://evil.test"})[0], 403)


if __name__ == "__main__":
    unittest.main()
