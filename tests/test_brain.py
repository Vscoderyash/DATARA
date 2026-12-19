import unittest
from api.brain import expand_concepts, rank_records, terms
from api.knowledge import _chat_retrieval_query


class BrainRankingTests(unittest.TestCase):
    def test_terms_removes_short_words_and_duplicates(self):
        self.assertEqual(terms("AI and machine learning AI"), {"ai", "machine", "learning"})

    def test_relevance_and_quality_rank_above_unrelated_record(self):
        rows = [
            {"id":"a","title":"Machine learning research","summary":"A useful paper","quality_score":90},
            {"id":"b","title":"Ocean weather report","summary":"Unrelated topic","quality_score":100},
        ]
        result = rank_records("machine learning", rows)
        self.assertEqual(result[0]["id"], "a")
        self.assertEqual(result[0]["match_terms"], ["learning", "machine"])

    def test_feedback_changes_order_for_equal_relevance(self):
        rows = [
            {"id":"a","title":"Machine learning","quality_score":70},
            {"id":"b","title":"Machine learning","quality_score":70},
        ]
        result = rank_records("machine learning", rows, feedback={"b":1})
        self.assertEqual(result[0]["id"], "b")

    def test_concept_alias_expansion_finds_related_phrase(self):
        rows = [
            {"id":"a","title":"Artificial intelligence research","summary":"New systems","quality_score":80},
            {"id":"b","title":"Ocean weather report","summary":"Unrelated topic","quality_score":90},
        ]
        result = rank_records("AI", rows)
        self.assertEqual(result[0]["id"], "a")
        self.assertTrue(result[0]["concept_match_terms"])
        self.assertTrue(result[0]["direct_match_terms"] == [])

    def test_single_generic_word_does_not_expand_unrelated_concepts(self):
        expanded, _ = expand_concepts({"renewable", "energy"})
        self.assertNotIn("power", expanded)
        self.assertNotIn("solar", expanded)

    def test_chat_framing_is_removed_before_brain_search(self):
        query, expanded = _chat_retrieval_query(
            "What does DATARA know about renewable energy? Give a concise answer based on its retrieved knowledge."
        )
        self.assertEqual(set(query.split()), {"renewable", "energy"})
        self.assertNotIn("power", expanded)

    def test_vector_similarity_is_returned_and_bounded(self):
        rows = [
            {"id":"a","title":"Machine learning systems","summary":"Neural network methods","quality_score":80},
            {"id":"b","title":"Machine learning news","summary":"Market update","quality_score":80},
        ]
        result = rank_records("machine learning", rows)
        self.assertTrue(result)
        self.assertTrue(all(0.0 <= row["vector_cosine"] <= 1.0 for row in result))
        self.assertIn("tfidf_cosine", result[0]["relevance_breakdown"])

    def test_empty_match_returns_empty(self):
        self.assertEqual(rank_records("astronomy", [{"id":"x","title":"cooking"}]), [])


if __name__ == "__main__":
    unittest.main()
