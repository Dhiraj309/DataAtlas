import pytest

from dataatlas.hf import DataAtlasError, validate_dataset_id


def test_valid_dataset_id():
    assert validate_dataset_id("owner/name") == "owner/name"


@pytest.mark.parametrize("repo_id", ["bad", "/bad", "bad/", "a/b/c", ""])
def test_invalid_dataset_id(repo_id):
    with pytest.raises(DataAtlasError):
        validate_dataset_id(repo_id)