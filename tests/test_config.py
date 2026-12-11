from facesort.config import Config


def test_extract_key_changes_with_extraction_params():
    assert Config().extract_key() != Config(frames_per_video=10).extract_key()
    assert Config().extract_key() != Config(use_sheet=False).extract_key()


def test_extract_key_ignores_clustering_params():
    assert Config().extract_key() == Config(merge_sim=0.9, min_blur=1.0).extract_key()
