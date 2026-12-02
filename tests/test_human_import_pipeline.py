import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "03_代码", "scripts")
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "03_代码", "src")
sys.path[:0] = [os.path.abspath(SCRIPTS_DIR), os.path.abspath(SRC_DIR)]

import human_import_pipeline as pipeline


class HumanImportPipelineTest(unittest.TestCase):
    def _run_pipeline(self, root, fail_publish=False):
        runtime_dir = os.path.join(root, "runtime")
        index_dir = os.path.join(root, "live-index")
        parsed_path = os.path.join(root, "processed", "parsed.json")
        checkpoint_path = os.path.join(runtime_dir, "checkpoint")
        os.makedirs(checkpoint_path)
        source_path = os.path.join(root, "source.xlsx")
        with open(source_path, "wb") as f:
            f.write(b"fixture")

        def fake_process_file(_source, output_path, progress_cb=None):
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as output:
                json.dump([{"conv_id": "1"}], output)
            return [{"conv_id": "1"}]

        def fake_build_index(_parsed, index_dir, progress_cb=None):
            os.makedirs(index_dir, exist_ok=True)
            return checkpoint_path

        fake_engine = SimpleNamespace(
            faiss_index=SimpleNamespace(ntotal=1),
            data=[{"conv_id": "1"}],
            index_dir=None,
        )
        patches = [
            patch.object(pipeline, "RUNTIME_DIR", runtime_dir),
            patch.object(pipeline, "INDEX_DIR", index_dir),
            patch.object(pipeline, "PARSED_CONVERSATIONS_PATH", parsed_path),
            patch("parse_conversations.process_file", side_effect=fake_process_file),
            patch("build_index.build_index", side_effect=fake_build_index),
            patch("search_engine.SearchEngine", return_value=fake_engine),
        ]
        if fail_publish:
            patches.append(patch.object(
                pipeline, "publish_human_index", side_effect=OSError("publish failed")
            ))

        with ExitStack() as stack:
            for active_patch in patches:
                stack.enter_context(active_patch)
            if fail_publish:
                with self.assertRaisesRegex(OSError, "publish failed"):
                    pipeline.rebuild_human_index(source_path)
            else:
                engine = pipeline.rebuild_human_index(source_path)
                self.assertIs(engine, fake_engine)
                self.assertTrue(os.path.isdir(index_dir))
                self.assertTrue(os.path.isfile(parsed_path))
                self.assertEqual(engine.index_dir, index_dir)
        return checkpoint_path

    def test_checkpoint_is_removed_only_after_successful_publication(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint_path = self._run_pipeline(root)
            self.assertFalse(os.path.exists(checkpoint_path))

        with tempfile.TemporaryDirectory() as root:
            checkpoint_path = self._run_pipeline(root, fail_publish=True)
            self.assertTrue(os.path.isdir(checkpoint_path))


if __name__ == "__main__":
    unittest.main()
