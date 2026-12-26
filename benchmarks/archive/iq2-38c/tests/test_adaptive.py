import random
import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from adaptive import crosscheck, questions, report, run
import heldout


class AdaptiveTest(unittest.TestCase):
    def test_plan_uses_one_existing_cache(self):
        from types import SimpleNamespace

        case = SimpleNamespace(
            models=Path("weights"),
            cache=Path("cache"),
            key_file=Path("key"),
            out=Path("results"),
            server=None,
            device="0",
            port=18796,
        )
        self.assertCountEqual(run.ORDER, report.RUNS)
        events = []
        for i, name in enumerate(run.ORDER):
            cmd = run.command(name, case)
            self.assertEqual(cmd[cmd.index("--cache") + 1], case.cache)
            if name == "live":
                self.assertNotIn("--adaptive-refresh", cmd)
                self.assertNotIn("--trace-refresh", cmd)
            else:
                self.assertEqual(cmd[cmd.index("--adaptive-refresh") + 1], report.RUNS[name][0])
            self.assertTrue(set(cmd).isdisjoint({"fill", "source-fill", "cold"}))
            for j, event in enumerate(("start", "end")):
                events.append(dict(run=name, event=event, utc=f"2026-01-01T00:00:{2 * i + j:02}+00:00"))
        report.validate_sessions(events)
        events[1]["event"] = "start"
        with self.assertRaises(ValueError):
            report.validate_sessions(events)
        case.collect = case.out
        case.source = Path("clean-source")
        for mode in ("off", "on"):
            cmd = crosscheck.command(case, mode)
            self.assertEqual(cmd[cmd.index("--cache") + 1], case.cache)
            self.assertEqual(cmd[cmd.index("--source") + 1], case.source)
            self.assertEqual("--adaptive-refresh" in cmd, mode == "off")
            self.assertTrue(set(cmd).isdisjoint({"fill", "source-fill", "cold"}))

    def test_no_reused_keys(self):
        stations, bins = questions.samples()
        self.assertEqual((len(stations), len(bins)), (16, 4))
        records = [x for pair in stations + bins for x in pair]
        self.assertEqual(len(set(records)), 40)
        self.assertTrue(all(a < 8400 and b >= 9400 for a, b in stations + bins))
        self.assertTrue(all(n % 5 == 0 for pair in stations for n in pair))
        self.assertTrue(all(n % 5 != 0 for pair in bins for n in pair))
        legacy = set(random.Random(1701).sample(range(1500, 14000, 5), 6))
        legacy.update((12355, 1875, 7310, 9325, 2080, 3510, 11700, 995))
        legacy.update(random.Random(50439).sample(sorted(set(range(600, 17700, 5)) - legacy), 24))
        legacy.update((15805, 2772, 11008, 16611, 1382, 12163))
        self.assertFalse(set(records) & legacy)
        stations2, bins2 = questions.samples(challenge=True)
        fresh = [x for pair in stations2 + bins2 for x in pair]
        self.assertEqual((len(stations2), len(bins2)), (7, 9))
        self.assertEqual(len(set(fresh)), 32)
        self.assertFalse(set(fresh) & (legacy | set(records)))

    def test_missing_and_reordered_lines(self):
        case = heldout.Case("reason-new_stock_01", [], ("56", "12"), ())
        visible = heldout.FINAL
        self.assertEqual(heldout.score(case, "56\n12" + visible + "12\n56")["line_hits"], [False, False])
        self.assertEqual(heldout.score(case, "56\n12")["line_hits"], [False, False])
        self.assertEqual(heldout.score(case, visible + "56")["line_hits"], [True, False])
        self.assertFalse(heldout.score(case, visible + "56\n12\n12")["exact"])

    def test_priority_and_overrides(self):
        lines = ["Dense attention phase request=5 remaining=8 generated=0 batch=8 observe=1 refresh=0 rows=0"]
        lines += [f"Dense attention observed request=5 layer=k{i} width=262144" for i in range(13)]
        lines += ["Dense refresh index request=5 rules=12 elapsed_us=117"]
        lines += [f"Dense anchored pages request=5 layer=k{i} count=2" for i in range(13)]
        lines += [
            "Dense attention phase request=5 remaining=-1 generated=42 batch=8 observe=0 refresh=0 rows=24576",
            "Dense targeted refresh request=5 generated=42 batch=8 match=4 ahead=1",
            "Dense attention phase request=5 remaining=-1 generated=128 batch=8 observe=0 refresh=1 rows=0",
        ]
        trace = "\n".join(lines)
        (row,) = report.parse(trace)
        self.assertEqual(row["pages"], 2)
        self.assertEqual(row["targets"], [[42, 8, 4, 1]])
        self.assertEqual(row["periodic"], [128])
        self.assertEqual(row["sparse_steps"], 0)
        self.assertEqual(report.parse(trace.replace("262144", "88320"), widths=[88320]), [row])
        with self.assertRaises(ValueError):
            report.parse(trace, widths=[88320])
        for bad in (trace.replace("count=2", "count=3", 1), trace.replace("generated=42", "generated=39", 1)):
            with self.assertRaises(ValueError):
                report.parse(bad)

    def test_archive_if_present(self):
        import json

        path = report.DATA / "runs.json"
        if not path.is_file():
            self.skipTest("Run the paired trials first")
        runs = json.loads(path.read_bytes())
        report.validate_sessions(json.loads((report.DATA / "sessions.json").read_bytes()))
        summary = report.summary(runs)
        self.assertEqual(summary, json.loads((report.DATA / "summary.json").read_bytes()))
        for label, row in summary["lookups"].items():
            self.assertEqual((row["questions"], row["fields"]), (41, 70), label)
        self.assertEqual(report.paired_csv(runs), (report.DATA / "paired.csv").read_text(encoding="utf8"))
        supplement = report.DATA / "crosscheck.json"
        if supplement.is_file():
            extra = json.loads(supplement.read_bytes())
            self.assertEqual(crosscheck.summarize(extra["runs"], runs), extra["summary"])
            extra["runs"]["on"]["requests"]["long_list2"]["timings"]["cache_n"] = 0
            with self.assertRaisesRegex(ValueError, "prefix"):
                crosscheck.summarize(extra["runs"], runs)
        portable = report.DATA / "portable.json"
        if portable.is_file():
            sample = json.loads(portable.read_bytes())
            libraries = runs["quality-on"]["settings"]["hashes"]
            self.assertEqual(sample["settings"]["cuda_sha256"], libraries["ggml-cuda.dll"])
            self.assertEqual(sample["settings"]["server_sha256"], libraries["llama-server-impl.dll"])
            self.assertEqual(set(sample["off"]), {"location", "copy1", "copy2"})
            self.assertEqual(set(sample["on"]), set(sample["off"]))
            for key, q in sample["on"].items():
                old = sample["off"][key]
                self.assertEqual(old["prompt_hash"], q["prompt_hash"])
                self.assertEqual(old["expected"], q["expected"])
                self.assertFalse(old["triggers"] or old["anchors"] or old["index"])
                self.assertTrue(q["index"] and q["triggers"])
                for row in (old, q):
                    self.assertEqual(row["timings"]["cache_n"], 130944)
                    self.assertEqual(row["restore"]["n_restored"], 130944)
                    self.assertEqual(row["timings"]["prompt_n"], 128)
                    self.assertEqual(row["layers"], 8)
                    self.assertTrue(all(int(batch) == 1 for _, batch in row["triggers"]))
        runs["quality-on"]["requests"]["reason-indirect_depot"]["timings"]["cache_n"] = 0
        with self.assertRaisesRegex(ValueError, "prefix"):
            report.validate(runs)


if __name__ == "__main__":
    unittest.main()
