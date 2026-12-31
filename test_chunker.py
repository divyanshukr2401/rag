import unittest

from chunker import STRATEGIES, chunk_records


RECORDS = [
    {
        "source": "example.pdf",
        "page": 1,
        "text": "First paragraph has a few words.\n\nSecond paragraph has more words.",
    }
]


class ChunkerTests(unittest.TestCase):
    def test_all_strategies_return_source_metadata(self):
        for strategy in STRATEGIES:
            kwargs = {}
            if strategy == "semantic":
                kwargs["embedder"] = lambda texts: [
                    [1.0, 0.0] if index % 2 == 0 else [0.0, 1.0]
                    for index, _ in enumerate(texts)
                ]
            chunks = chunk_records(
                RECORDS, strategy=strategy, max_chars=30, overlap=5, **kwargs
            )
            self.assertTrue(chunks)
            self.assertTrue(all(chunk["meta"]["chunking"] == strategy for chunk in chunks))

    def test_strategy_and_settings_are_part_of_ids(self):
        paragraph = chunk_records(RECORDS, strategy="paragraph")
        fixed = chunk_records(RECORDS, strategy="fixed")
        custom = chunk_records(RECORDS, strategy="fixed", max_chars=40, overlap=5)
        self.assertNotEqual(paragraph[0]["id"], fixed[0]["id"])
        self.assertNotEqual(fixed[0]["id"], custom[0]["id"])
        self.assertEqual(paragraph, chunk_records(RECORDS, strategy="paragraph"))

    def test_semantic_requires_embedder(self):
        with self.assertRaisesRegex(ValueError, "embedding function"):
            chunk_records(RECORDS, strategy="semantic")

    def test_overlap_must_be_smaller_than_size(self):
        with self.assertRaises(ValueError):
            chunk_records(RECORDS, strategy="fixed", max_chars=10, overlap=10)

    def test_stitched_record_keeps_pages_for_cross_page_chunks(self):
        records = [
            {
                "source": "multi-page.pdf",
                "text": "a" * 10 + " " + "b" * 10,
                "_page_ranges": [(0, 10, 1), (11, 21, 2)],
            }
        ]
        chunks = chunk_records(records, strategy="fixed", max_chars=15, overlap=1)

        self.assertEqual([chunk["meta"]["page"] for chunk in chunks], ["1-2", 2])


if __name__ == "__main__":
    unittest.main()
