import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "03_代码", "scripts")
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "03_代码", "src")
sys.path[:0] = [os.path.abspath(SCRIPTS_DIR), os.path.abspath(SRC_DIR)]

import build_index as build_index_module
from build_index import build_index


class BuildIndexCheckpointTest(unittest.TestCase):
    def test_resumes_after_failed_embedding_batch_without_repeating_completed_batches(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            parsed_path = os.path.join(temp_dir, "parsed.json")
            index_dir = os.path.join(temp_dir, "staged-index")
            checkpoint_dir = os.path.join(temp_dir, "checkpoints")
            data = [
                {
                    "conv_id": str(i),
                    "problem_text": text,
                    "solution_text": f"solution {text}",
                    "models": [],
                    "error_codes": [],
                    "media_summary": {},
                }
                for i, text in enumerate(("alpha", "beta", "gamma", "delta", "epsilon"))
            ]
            with open(parsed_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)

            requests = []
            should_fail = True

            def fake_embeddings(texts, batch_size):
                nonlocal should_fail
                requests.append(list(texts))
                if texts == ["gamma", "delta"] and should_fail:
                    should_fail = False
                    raise RuntimeError("temporary provider failure")
                return [[float(len(text)), 1.0] for text in texts]

            old_batch_size = build_index_module.BATCH_SIZE
            build_index_module.BATCH_SIZE = 2
            try:
                with patch("api_config.is_api_configured", return_value=True), patch(
                    "api_config.load_config",
                    return_value={
                        "embedding_api_url": "https://embedding.example/v1",
                        "embedding_model": "test-model",
                        "embedding_dimensions": 2,
                    },
                ), patch("api_client.call_embeddings", side_effect=fake_embeddings):
                    with self.assertRaisesRegex(RuntimeError, "temporary provider failure"):
                        build_index(
                            parsed_path,
                            index_dir=index_dir,
                            checkpoint_dir=checkpoint_dir,
                        )

                    build_index(
                        parsed_path,
                        index_dir=index_dir,
                        checkpoint_dir=checkpoint_dir,
                    )

                    self.assertEqual(
                        requests,
                        [["alpha", "beta"], ["gamma", "delta"],
                         ["gamma", "delta"], ["epsilon"]],
                    )
                    import faiss

                    index = faiss.read_index(os.path.join(index_dir, "faiss.index"))
                    self.assertEqual(index.ntotal, 5)
                    checkpoint_tasks = os.listdir(checkpoint_dir)
                    self.assertEqual(len(checkpoint_tasks), 1)
                    with open(os.path.join(
                        checkpoint_dir, checkpoint_tasks[0], "manifest.json"
                    ), "r", encoding="utf-8") as f:
                        manifest = json.load(f)
                    self.assertEqual(manifest["completed_count"], 5)

                    # A changed source gets a different cache; stale vectors may
                    # never be paired with new conversation data.
                    data[0]["problem_text"] = "changed"
                    with open(parsed_path, "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False)
                    build_index(
                        parsed_path, index_dir=index_dir, checkpoint_dir=checkpoint_dir
                    )
                    self.assertEqual(
                        requests[-3:],
                        [["changed", "beta"], ["gamma", "delta"], ["epsilon"]],
                    )
            finally:
                build_index_module.BATCH_SIZE = old_batch_size


if __name__ == "__main__":
    unittest.main()
