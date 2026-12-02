import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bench import RunMetrics, estimate_tokens, run_prompt, summarize_runs


class EstimateTokensTests(unittest.TestCase):
    def test_counts_words_and_punctuation(self) -> None:
        self.assertEqual(estimate_tokens("Hello, local model!"), 5)


class SummarizeRunsTests(unittest.TestCase):
    def test_averages_metrics_for_each_prompt(self) -> None:
        results = [
            RunMetrics("coding", "prompt", 100.0, 20.0, 500.0, 10),
            RunMetrics("coding", "prompt", 200.0, 30.0, 700.0, 20),
        ]

        summary = summarize_runs(results)[0]

        self.assertEqual(summary.runs, 2)
        self.assertEqual(summary.output_tokens, 15)
        self.assertEqual(summary.ttft_ms, 150)
        self.assertEqual(summary.tokens_per_second, 25)
        self.assertEqual(summary.total_latency_ms, 600)

    def test_missing_ttft_does_not_break_summary(self) -> None:
        results = [RunMetrics("summary", "prompt", None, 0.0, 10.0, 0)]

        self.assertIsNone(summarize_runs(results)[0].ttft_ms)


class StreamingMetricsTests(unittest.TestCase):
    def test_ttft_starts_at_first_nonempty_content_delta(self) -> None:
        chunks = [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=""))]
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello, "))]
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="world!"))]
            ),
        ]
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: iter(chunks))
            )
        )

        with patch("bench.time.perf_counter", side_effect=[10.0, 10.25, 11.0]):
            result = run_prompt(client, "model", "coding", "prompt", 32)

        self.assertEqual(result.ttft_ms, 250)
        self.assertEqual(result.total_latency_ms, 1000)
        self.assertEqual(result.output_tokens, 4)
        self.assertAlmostEqual(result.tokens_per_second, 4 / 0.75)


if __name__ == "__main__":
    unittest.main()
