"""Offline regression tests: python -m unittest test_research -v."""
import unittest
import matcher
import research
from samples import SAMPLE_JD, SAMPLE_RESUMES


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.requirements = matcher.extract_requirements(SAMPLE_JD)
        self.skills = matcher.find_skills(SAMPLE_JD)
        self.text = SAMPLE_RESUMES['Aisha Khan']

    def analyze(self, text):
        return matcher.analyze_candidate(self.requirements, self.skills, text, None, .30, .15, .6)

    def test_fallback(self):
        result = self.analyze(self.text)
        self.assertEqual(result['transformer_only'], 0)
        self.assertEqual(len(result['evidence']), 8)
        self.assertTrue(0 <= result['score'] <= 100)

    def test_duplicate_invariance(self):
        self.assertEqual(self.analyze(self.text)['score'], self.analyze(self.text + '\n' + self.text)['score'])

    def test_threshold_validation(self):
        with self.assertRaises(ValueError):
            matcher.analyze_candidate(self.requirements, self.skills, self.text, None, .2, .3, .6)

    def test_ndcg(self):
        self.assertAlmostEqual(research.ndcg([3, 2, 1], [2, 1, 0]), 1)
        self.assertLess(research.ndcg([1, 2, 3], [2, 1, 0]), 1)
        self.assertEqual(research.ndcg([1, 1], [2, 0]), research.ndcg([1, 1], [0, 2]))

    def test_benchmark(self):
        data = research.benchmark(None, .3, .15, .6)
        self.assertEqual(len(data), 9)
        self.assertNotIn('Transformer', data.Method.values)
        self.assertTrue(data['NDCG@3'].between(0, 1).all())

    def test_ablation_endpoints(self):
        result = self.analyze(self.text)
        curve = research.sensitivity({'A': result})
        self.assertEqual(curve.iloc[0].Score, result['skill_score'])
        self.assertEqual(curve.iloc[-1].Score, result['requirement_score'])

    def test_alternative_skill(self):
        groups = matcher.skill_groups(['Use PyTorch or TensorFlow'], {'pytorch', 'tensorflow'})
        self.assertEqual(groups, [{'pytorch', 'tensorflow'}])
        result = matcher.analyze_candidate(['Use PyTorch or TensorFlow'], {'pytorch', 'tensorflow'},
                                           'Trained models with PyTorch.', None, .3, .15, .6)
        self.assertEqual(result['skill_score'], 100)

    def test_priorities(self):
        requirement = self.requirements[0]
        result = matcher.analyze_candidate(self.requirements, self.skills, self.text, None, .3, .15, .6, [requirement])
        self.assertEqual(result['evidence'][0]['importance'], 2)
        self.assertEqual(result['evidence'][1]['importance'], 1)

    def test_paraphrase(self):
        data = research.paraphrase_benchmark(None)
        self.assertEqual(len(data), 8)
        self.assertTrue(data['Reciprocal rank'].between(0, 1).all())


if __name__ == '__main__':
    unittest.main()
