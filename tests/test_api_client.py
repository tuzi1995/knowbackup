import os
import sys
import unittest
from unittest.mock import patch

SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "03_代码", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

import api_client


class ApiClientTest(unittest.TestCase):
    def test_closed_output_pipe_does_not_retry_successful_embedding_request(self):
        class Response:
            status_code = 200
            text = ""

            @staticmethod
            def json():
                return {"data": [{"index": 0, "embedding": [0.25, 0.75]}]}

        with patch.object(api_client, "load_config", return_value={
            "embedding_api_url": "https://embedding.example/v1",
            "embedding_api_key": "test-key",
            "embedding_model": "test-model",
            "embedding_dimensions": 2,
        }), patch.object(api_client.requests, "post", return_value=Response()) as post, \
                patch("builtins.print", side_effect=BrokenPipeError):
            result = api_client.call_embeddings(["test"], batch_size=1)

        self.assertEqual(result, [[0.25, 0.75]])
        post.assert_called_once()


if __name__ == "__main__":
    unittest.main()
