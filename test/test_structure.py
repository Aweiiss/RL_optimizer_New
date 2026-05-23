from pathlib import Path


def test_project_layout_exists():
    assert Path("main-for_platform.py").exists()
    assert Path("rl_optimizer/search/search_method/exhaustive_search.py").exists()
