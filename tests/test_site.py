from __future__ import annotations

import importlib.util
from pathlib import Path

from salesbot.config import ModelConfig

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "build_site.py")
build_site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_site)


def test_links_work_under_a_sub_path():
    html = '<a href="/">Chat</a><a href="/about">How</a><link href="/static/css/app.css"><script src="/static/js/x.js">'
    assert build_site.relative_links(html) == (
        '<a href="index.html">Chat</a><a href="about.html">How</a>'
        '<link href="static/css/app.css"><script src="static/js/x.js">'
    )


def test_pages_run_the_matcher_in_the_browser(tmp_path):
    build_site.render_pages(ModelConfig(artifacts_dir=str(tmp_path / "artifacts")), tmp_path)

    chat = (tmp_path / "index.html").read_text(encoding="utf-8")
    about = (tmp_path / "about.html").read_text(encoding="utf-8")
    assert 'src="static/js/matcher.js"' in chat
    assert 'data-api=""' in chat
    assert "BERT, the shortlist re-ranked" not in about
    assert "/api/v1/predict" not in about
    assert (tmp_path / "performance.html").exists()
    assert (tmp_path / "static" / "js" / "matcher.js").exists()
