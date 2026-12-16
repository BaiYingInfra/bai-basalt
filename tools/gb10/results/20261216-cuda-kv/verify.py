"""Replay the GB10 scheduling checks on JSONL from this workload (no GPU needed)."""
import json
from pathlib import Path
from statistics import mean
import unittest

root = Path(__file__).parent


class ScheduleChecks(unittest.TestCase):
    def test_fixed_placement_runs(self):
        for group in ("final", "repeat", "skip", "flash", "mini", "q36"):
            with self.subTest(group=group):
                rows = [json.loads(line) for line in (root / (group + ".jsonl")).read_text().splitlines()]
                self.assertEqual([r["arm"] for r in rows], list("ABBA"))
                self.assertEqual([r["trial"] for r in rows], [1, 2, 3, 4])
                self.assertEqual(len({(r["model"], r.get("slots"), r.get("placement"), r.get("bridge"),
                                       r["decode"]["prompt_tokens"]) for r in rows}), 1)
                measurements = [r["decode"] for r in rows]
                for r, d in zip(rows, measurements):
                    self.assertEqual([a.strip() for a in r["answers"]], ["4", "5"])
                    self.assertEqual((d["cached_tokens"], d["generated_tokens"], d["finish_reason"]), (0, 512, "length"))
                    # Recorded durations are rounded to four decimal places.
                    for rate, count, seconds in (("client_pp_tps", d["prompt_tokens"], "ttft_s"),
                                                 ("client_dec_tps", 511, "client_gen_s")):
                        self.assertAlmostEqual(d[rate], count / d[seconds], delta=0.006 + count * 0.000051 / d[seconds]**2)
                    candidate = r["arm"] == "B"
                    if group in ("mini", "q36"):
                        self.assertEqual(r["batch"], 512)
                        self.assertEqual(r["graph"], {"GGML_CUDA_GRAPH_OPT": "0",
                                                     "GGML_CUDA_GRAPH_CHUNK_SIZE": "0" if candidate else "512"})
                    else:
                        self.assertFalse(r["adaptive"])
                        self.assertEqual((r["context"], r["floor"]), (262144, 8192 if candidate else 0))
                        self.assertEqual(r["spec"], 0 if group == "flash" else 4)
                        if group == "skip":
                            self.assertEqual(r["park_min_tokens"], 1024)
                            self.assertFalse(r["park"])
                        if r["spec"]:
                            self.assertGreater(int(r["drafts"][1]), 0)
                            if candidate:
                                self.assertEqual(len(r["growth"]), 1)
                                self.assertFalse(r["trims"], "lookahead reclaimed before decoding")
                                self.assertGreaterEqual(int(r["growth"][0][0]), d["prompt_tokens"] + d["generated_tokens"])
                for metric in ("client_pp_tps", "client_dec_tps"):
                    v = [d[metric] for d in measurements]
                    a, b = mean(v[::3]), mean(v[1:3])
                    print(f"{group} {metric} {a:.2f} -> {b:.2f} ({(b/a-1)*100:+.2f}%)")
                self.assertEqual(len({d["sha256"] for d in measurements}), 1, "generated text differs")


if __name__ == "__main__":
    unittest.main()
