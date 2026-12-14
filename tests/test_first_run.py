import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_代码' / 'src'))
import web_app


def test_empty_checkout_can_open_settings_and_search_after_import(tmp_path, monkeypatch):
    with patch.object(web_app, 'SearchEngine') as create:
        assert web_app.load_human_index(tmp_path) is None
        create.assert_not_called()
        monkeypatch.setattr(web_app, 'engine', None)
        client = web_app.app.test_client()
        assert client.get('/').status_code == 200
        assert client.get('/api/stats').json['total'] == 0
        assert client.get('/api/search?q=test').status_code == 503
        assert client.get('/api/conversation/1').status_code == 503
        (tmp_path / 'model_info.json').touch()
        for name in ('data.json', 'faiss.index', 'bm25.pkl'):
            (tmp_path / name).touch()
        monkeypatch.setattr(web_app, 'engine', web_app.load_human_index(tmp_path))
        create.assert_called_once_with(str(tmp_path))
        create.return_value.get_conversation.return_value = {'conv_id': '1'}
        assert client.get('/api/conversation/1').json == {'conv_id': '1'}
