import copy
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "03_代码", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

import web_app


class UpdateErrorReportingTest(unittest.TestCase):
    def test_status_and_private_log_keep_error_detail_but_redact_credentials(self):
        secret = "test-secret-do-not-expose-987654"
        previous_status = copy.deepcopy(web_app.update_status)
        try:
            with tempfile.TemporaryDirectory() as temp_dir, \
                    patch("paths.RUNTIME_DIR", temp_dir), \
                    patch("api_config.load_config", return_value={
                        "embedding_api_key": secret,
                        "reranker_api_key": "",
                        "llm_api_key": "",
                    }), \
                    patch(
                        "human_import_pipeline.rebuild_human_index",
                        side_effect=RuntimeError(
                            f"provider rejected request with Bearer {secret}"
                        ),
                    ):
                web_app._run_update("unused.xlsx", corpus="human")
                response = web_app.app.test_client().get("/api/update-status")
                status = response.get_json()
                self.assertIn("RuntimeError", status["error"])
                self.assertIn("provider rejected request", status["error"])
                self.assertNotIn(secret, response.get_data(as_text=True))

                log_path = os.path.join(temp_dir, "update_errors.log")
                with open(log_path, "r", encoding="utf-8") as log_file:
                    log = log_file.read()
                self.assertIn("provider rejected request", log)
                self.assertIn("<REDACTED>", log)
                self.assertNotIn(secret, log)
                self.assertEqual(os.stat(log_path).st_mode & 0o777, 0o600)
        finally:
            web_app.update_status.clear()
            web_app.update_status.update(previous_status)


if __name__ == "__main__":
    unittest.main()
