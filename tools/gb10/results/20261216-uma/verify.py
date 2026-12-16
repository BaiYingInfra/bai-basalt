"""Audit the captured GB10 single-session runs. Optionally extract return-turn timing from local logs."""
import json
from pathlib import Path
import re
from statistics import mean
import sys
import unittest

root = Path(__file__).parent
prompts = dict(q4=4086, flash=4075, mini=3245, q36=3756, cold=4075, pair=4075)
prompts.update({"pair-q4": 4086, "mini-wide": prompts["mini"], "q36-wide": prompts["q36"]})


def rows(group):
    return [json.loads(line) for line in (root / (group + ".jsonl")).read_text().splitlines()]


def key(r):
    return f"{r['trial']}{r['arm']}-{r['attempt']}"


def extract(directory):
    records = {}
    for name in ("q4", "flash", "cold", "pair", "pair-q4"):
        records[name] = {}
        for r in rows(name):
            log = directory / ("replay" if name == "q4" else name) / (key(r) + ".log")
            suffix = log.read_text().rsplit(" start\n", 1)[1]
            records[name][key(r)] = dict(
                park=re.findall(r"outgoing conversation of (\d+) tokens went to RAM \(([\d.]+) MiB\) in ([\d.]+) ms", suffix),
                restore=re.findall(r"restored (\d+) tokens .*?in ([\d.]+) ms", suffix),
                elapsed_ms=int(re.search("status=200 elapsed_ms=([0-9]+)", suffix)[1]))
    (root / "return.json").write_text(json.dumps(records, indent=2) + "\n")


class Check(unittest.TestCase):
    def test_prefault(self):
        sample, = [r for r in rows("park") if not r["interference"]]
        self.assertEqual(sample["reserve_mib"], 128)
        self.assertTrue(any(0 < int(n) <= 128 for n in sample["reuse_mib"]))
        self.assertEqual(sample["resumed"], "5")
        self.assertEqual(sample["decode"]["generated_tokens"], 512)

    def test_abba(self):
        returned = json.loads((root / "return.json").read_text())
        for name, prompt in prompts.items():
            with self.subTest(name=name):
                attempts = rows(name)
                for r in attempts:
                    self.assertEqual(len(r["idle"]), 5)
                    for gpu, cpu, psi, mib in r["idle"]:
                        self.assertTrue(gpu <= 10 and cpu <= 20 and psi <= 1 and mib >= 52*1024)
                samples = [r for r in attempts if not r["interference"]]
                self.assertEqual([r["trial"] for r in samples], [1, 2, 3, 4])
                self.assertEqual([r["arm"] for r in samples], list("ABBA"))
                self.assertEqual(len({(r["model"], r.get("slots"), r.get("placement")) for r in samples}), 1)
                a, b, c, d = [r["binary"] for r in samples]
                self.assertTrue(a == d and b == c and a != b)
                for r in samples:
                    data = r["decode"]
                    self.assertEqual([s.strip() for s in r["answers"]] + [r["resumed"]], ["4", "5", "5"])
                    self.assertEqual((data["prompt_tokens"], data["cached_tokens"], data["generated_tokens"],
                                      data["finish_reason"]), (prompt, 0, 512, "length"))
                    for field, count, elapsed in (("client_pp_tps", prompt, data["ttft_s"]),
                                                  ("client_dec_tps", 511, data["client_gen_s"])):
                        self.assertAlmostEqual(data[field], count/elapsed, delta=.006 + count*.000051/elapsed**2)
                    if name in returned:
                        self.assertEqual(r["context"], 262144)
                        self.assertEqual(r["flags"], ["--kv-pool", "8192", "--spec", "4" if name in ("q4", "pair-q4") else "0"])
                        self.assertEqual(len(r["park"]), 1)
                        turn = returned[name][key(r)]
                        self.assertEqual(len(turn["restore"]), 1)
                        self.assertEqual(len(turn["park"]), 1)
                        self.assertEqual(int(turn["park"][0][0]), prompt + 511)
                        if name in ("cold", "pair"):
                            self.assertGreater(r["read_bytes"], 0)
                            self.assertGreaterEqual(r["majflt"], 0)
                        if name in ("q4", "pair-q4"):
                            self.assertGreater(int(r["drafts"][1]), 0)
                        if r["arm"] == "B":
                            self.assertTrue(r["runs"])
                            for jobs, reads in r["runs"]:
                                width = 2 if name.startswith("pair") else 4
                                self.assertTrue(int(reads) < int(jobs) <= width*int(reads))
                    else:
                        wide = name.endswith("-wide") and r["arm"] == "B"
                        flags = ["--gguf-batch-size", "1024", "--gguf-pipeline"] if wide else []
                        self.assertEqual((r["context"], r["flags"]), (8192, flags))
                print(name, "excluded", len(attempts)-4, "hashes", [r["decode"]["sha256"][:8] for r in samples])
                for metric in ("client_pp_tps", "client_dec_tps", "ready_s"):
                    v = [r[metric] if metric in r else r["decode"][metric] for r in samples]
                    x, y = mean(v[::3]), mean(v[1:3])
                    print(metric, *v, f"{x:.2f} → {y:.2f} ({100*(y/x-1):+.2f}%)")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--extract":
        extract(Path(sys.argv[2]))
    else:
        unittest.main()
