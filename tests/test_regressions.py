import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from documind.access import BudgetExceeded, reserve_call
from documind.readers import read_sections
from documind.retrieval import select_passages


class RegressionTests(unittest.TestCase):
    def test_source_coverage(self):
        files = {}
        for i in range(7):
            files[i] = {"name": str(i), "chunks": [("page", str(j)) for j in range(10)],
                        "vectors": np.full((10, 1), 1 / (1 + i))}
        for overview in (True, False):
            rows = select_passages(files, list(files), np.array([1]), overview)
            self.assertEqual({row[0] for row in rows}, {str(i) for i in files})
            scope = select_passages(files, [2, 4], np.array([1]), overview)
            self.assertEqual({row[0] for row in scope}, {"2", "4"})

    def test_independent_transcripts(self):
        client = Mock()
        client.models.generate_content.side_effect = [
            SimpleNamespace(text='{"transcript":"First fact."}'),
            SimpleNamespace(text='{"transcript":"Second fact."}'),
            SimpleNamespace(text='{"transcript":""}')]
        for name, expected in [("a.wav","First fact."), ("b.mp3","Second fact.")]:
            self.assertEqual(read_sections(name, b"fake", client, "test"), [("Transcript", expected)])
        with self.assertRaisesRegex(ValueError, "intelligible"):
            read_sections("silent.wav", b"fake", client, "test")

    def test_quota_across_concurrent_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            def use(_):
                try:
                    reserve_call("account", Path(directory) / "usage.db", 3)
                    return True
                except BudgetExceeded:
                    return False
            with ThreadPoolExecutor(max_workers=6) as pool:
                self.assertEqual(sum(pool.map(use, range(12))), 3)

    def test_paid_access_uses_active_configured_price(self):
        from unittest.mock import patch
        from documind.access import subscribed
        def listing(resource, params, secret):
            self.assertEqual(secret, "test-secret")
            if resource == "customers":
                self.assertEqual(params, {"email": "test@example.com"})
                return iter([{"id": "customer"}])
            self.assertEqual(params, {"customer": "customer", "status": "active", "price": "price_test"})
            return iter([{"id": "subscription"}])
        with patch("documind.access.stripe_pages", side_effect=listing):
            self.assertTrue(subscribed.__wrapped__("test@example.com", "price_test", "test-secret"))
        with patch("documind.access.stripe_pages", return_value=iter([])):
            self.assertFalse(subscribed.__wrapped__("test@example.com", "price_test", "test-secret"))

    def test_paid_mode_blocks_unconfigured_service(self):
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest
        app = Path(__file__).resolve().parents[1] / "app.py"
        with patch.dict("os.environ", {"DOCUMIND_MODE": "paid", "STRIPE_SECRET_KEY": ""}):
            result = AppTest.from_file(str(app)).run()
        self.assertFalse(result.exception)
        self.assertTrue(result.error)
        self.assertFalse(result.file_uploader)

    def test_passage_search_ranks_exact_reference_and_excludes_unrelated_file(self):
        from documind.search import passage_matches
        rows = [("guide.txt", "Page 2", "Bring a pencil. The room code is AZ-409."),
                ("menu.txt", "Text", "Lunch includes soup.")]
        matches = passage_matches("AZ-409", rows, [0.2, 0.1], lambda sentences: np.zeros(len(sentences)))
        self.assertEqual(matches, [(*rows[0], "The room code is AZ-409.")])
        self.assertEqual(passage_matches("submarine repair", rows, [0.04, 0.1], lambda _: []), [])

    def test_passage_search_can_match_by_meaning_without_shared_terms(self):
        from documind.search import passage_matches
        rows = [("calendar.txt", "Text", "Doors open at dawn.")]
        found = passage_matches("When does entry begin?", rows, [0.65], lambda _: [0.65])
        self.assertEqual(found[0][3], rows[0][2])

    def test_hosted_search_uses_public_sample_even_with_private_database(self):
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest
        from streamlit import config

        app = Path(__file__).resolve().parents[1] / "app.py"
        original = config.get_option
        for mode, address in [("paid", "127.0.0.1"), ("local", "0.0.0.0")]:
            with (
                self.subTest(mode=mode, address=address),
                patch.dict("os.environ", {"DOCUMIND_MODE": mode}),
                patch("documind.access.access_budget", return_value=None),
                patch("streamlit.get_option", side_effect=lambda key: address if key == "server.address" else original(key)),
                patch("chromadb.PersistentClient") as private,
            ):
                result = AppTest.from_file(str(app)).run()
                self.assertIn("Searching the public sample.", [c.value for c in result.caption])
                private.assert_not_called()
                self.assertFalse(result.exception)

    def test_chat_content_and_evidence_are_plain_text(self):
        from streamlit.testing.v1 import AppTest
        example = "![example](https://example.invalid/image.png)"
        result = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        result.session_state["messages"] = [{"role":"assistant", "content":example,
                                            "sources":[(example, example, example)]}]
        from unittest.mock import patch
        with patch.dict("os.environ", {"DOCUMIND_MODE": "local"}):
            result.run()
        self.assertFalse(result.exception)
        self.assertIn(example, [element.value for element in result.text])
        self.assertFalse(any(example in e.value for e in [*result.markdown, *result.caption]))
