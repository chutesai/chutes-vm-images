import pytest
from chutes_guest_common.private_mounts import MountDeclarationV1, validate_mounts

BASE = dict(
    name="data",
    volume_id="11111111-1111-4111-8111-111111111111",
    path="/mnt/data",
    custody_policy_id="a" * 64,
)


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/cache/x",
        "/run/x",
        "/mnt/../etc",
        "/mnt//x",
        "/mnt/x:rw",
        "/mnt/x/",
        "/proc/x",
        "/etc/keys",
        "/mnt/\x00",
    ],
)
def test_mount_paths_cannot_overlay_managed_authority(path):
    with pytest.raises(ValueError):
        MountDeclarationV1(**{**BASE, "path": path})


def test_mounts_reject_overlap_duplicates_and_unknown_fields():
    for values in (
        [BASE, BASE],
        [BASE, {**BASE, "name": "child", "path": "/mnt/data/child"}],
        [{**BASE, "key": "secret"}],
    ):
        with pytest.raises(ValueError):
            validate_mounts(values)
    assert validate_mounts([BASE])[0].required is True


@pytest.mark.parametrize(
    "epochs", [None, [], [1, 1], [2, 1], [True], list(range(1, 66)), [2]]
)
def test_read_epoch_preload_is_complete_bounded_and_canonical(epochs):
    from types import SimpleNamespace
    from chutes_guest_common.private_mounts import read_key_epochs

    with pytest.raises(ValueError):
        read_key_epochs(
            SimpleNamespace(
                content_key_epoch=1, key_release={"read_key_epochs": epochs}
            )
        )


def test_read_epochs_allow_retiring_history_with_current_write_epoch():
    from types import SimpleNamespace
    from chutes_guest_common.private_mounts import read_key_epochs

    assert read_key_epochs(
        SimpleNamespace(content_key_epoch=3, key_release={"read_key_epochs": [1, 2, 3]})
    ) == [1, 2, 3]
