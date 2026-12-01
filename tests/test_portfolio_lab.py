from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from portfolio_lab import experiments, llm_eval, recommendations

ROOT = Path(__file__).resolve().parents[1]


class RecommendationTest(unittest.TestCase):
    def test_time_split_excludes_future_catalog_and_seen_items(self):
        E = recommendations.Event
        events = [E("a", "red", 1), E("b", "blue", 2), E("c", "red", 2),
                  E("a", "red", 3), E("a", "blue", 4), E("b", "future", 4),
                  E("unknown", "red", 4), E("c", "red", 4)]
        split = recommendations.chronological_split(events, cutoff=2)
        self.assertEqual(split.histories["a"], {"red"})
        self.assertEqual(split.targets, {"a": "blue"})
        self.assertEqual(split.catalog, {"red", "blue"})
        self.assertEqual((split.new_users, split.cold_items, split.users_without_novel_items), (1, 1, 1))
        scorer = recommendations.rankers(split, minimum_support=1)["itemknn"]
        self.assertEqual(scorer({"red"}, 10), ["blue"])
        self.assertEqual(recommendations.evaluate(split, scorer, 10).recall, 1)

    def test_demo_beats_popularity_under_fixed_time_split(self):
        report = recommendations.report(recommendations.demo_events(), cutoff=8, k=10)
        self.assertEqual(report["training_users"], 450)
        self.assertEqual(report["models"]["itemknn"]["evaluated_users"], 450)
        self.assertGreater(report["models"]["itemknn"]["ndcg"], report["models"]["popularity"]["ndcg"])


class ExperimentsTest(unittest.TestCase):
    def test_constant_covariate_returns_raw_analysis(self):
        O = experiments.Observation
        sample = [O("0", "A", 0, 0), O("1", "A", 0, 1), O("2", "B", 0, 1), O("3", "B", 0, 1)]
        result = experiments.analyze(sample)
        self.assertEqual(result["raw"], result["cuped"])
        self.assertEqual(result["theta"], 0)
        self.assertEqual(result["allocation"]["srm_p_value"], 1)
        self.assertEqual(result["raw"]["lift"], 0.5)

    def test_duplicate_user_and_invalid_assignment_are_rejected(self):
        O = experiments.Observation
        sample = [O("0", "A", 1, 0), O("0", "B", 1, 1)]
        with self.assertRaisesRegex(ValueError, "one row"):
            experiments.analyze(sample)
        with self.assertRaisesRegex(ValueError, "binary"):
            experiments.analyze([O("0", "A", 1, 2)])


class LLMEvaluationTest(unittest.TestCase):
    def test_normalization_and_invalid_ambiguous_predictions(self):
        self.assertEqual(llm_eval.parse_number("Ответ: −1,75"), Fraction(-7, 4))
        self.assertEqual(llm_eval.parse_number("answer: 5/2"), Fraction(5, 2))
        for text in ("17 или 19", "3/0", "1e3", "about 1"):
            self.assertIsNone(llm_eval.parse_number(text))

    def test_paired_metrics_include_invalid_answers_and_all_examples(self):
        answers = llm_eval.read_answers(ROOT / "examples/llm/answers.csv", "baseline", "with_tools")
        report = llm_eval.evaluate(answers)
        self.assertEqual(report["overall"]["examples"], 12)
        self.assertEqual(report["overall"]["baseline"]["invalid"], 1)
        self.assertEqual(report["overall"]["paired"], {"improved": 3, "regressed": 0, "unchanged_correctness": 9})
        self.assertEqual(report["difficulty/Hard"]["candidate"]["correct"], 3)

    def test_duplicate_task_per_language_is_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "answers.csv"
            path.write_text("id,lang,level,expected,baseline,with_tools\nx,ru,Easy,1,1,1\nx,ru,Hard,1,1,1\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                llm_eval.read_answers(path, "baseline", "with_tools")


if __name__ == "__main__":
    unittest.main()
