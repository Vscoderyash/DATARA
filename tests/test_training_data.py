import unittest

from training.data import normalize_corpus


class TrainingCorpusTests(unittest.TestCase):
    def test_filters_unattributed_or_short_records(self):
        rows, stats = normalize_corpus([
            {"id":"short", "title":"OK", "text":"Too short", "source":"News", "url":"https://news.test/a"},
            {"id":"no-source", "title":"Research report", "text":"x" * 100, "url":"https://news.test/b"},
            {"id":"bad-url", "title":"Research report", "text":"x" * 100, "source":"News", "url":"javascript:alert(1)"},
        ])
        self.assertEqual(rows, [])
        self.assertEqual(stats, {"received":3,"kept":0,"filtered_unusable":3,"duplicates":0})

    def test_normalizes_and_deduplicates_with_attribution(self):
        base = {
            "id":"record-1", "title":" <b>Research</b>  update ",
            "text":"A useful source attributed summary. " * 4,
            "source":"Example News", "url":"https://example.test/story",
            "tags":[" science ", ""],
        }
        rows, stats = normalize_corpus([
            base,
            {**base, "id":"record-2"},
            {**base, "id":"record-1", "text":"Different but already seen ID " + "x" * 80},
        ])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["title"], "Research update")
        self.assertEqual(rows[0]["source"], "Example News")
        self.assertEqual(rows[0]["url"], "https://example.test/story")
        self.assertEqual(rows[0]["tags"], ["science"])
        self.assertEqual(stats, {"received":3,"kept":1,"filtered_unusable":0,"duplicates":2})


if __name__ == "__main__":
    unittest.main()
