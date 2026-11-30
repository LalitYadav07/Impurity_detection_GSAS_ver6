"""Pure temporary-directory checks for the CI writeability seam."""
import json
import os
from pathlib import Path

import pytest

from pnc_output_preflight import check


def test_current_identity_writes_reads_and_removes_only_probe(tmp_path):
    (tmp_path/'existing').write_text('keep')
    (tmp_path/'image-config-user.json').write_text('"1000:1000"')
    value = check(tmp_path, os.getuid(), os.getgid())
    assert value['writeable'] and value['native_calls'] == 0
    assert value['output_uid'] == tmp_path.stat().st_uid
    assert value['image_config_user'] == '1000:1000'
    assert not (tmp_path/'pnc-write-probe').exists()
    assert (tmp_path/'existing').read_text() == 'keep'
    assert json.loads((tmp_path/'OUTPUT-IDENTITY.json').read_text()) == value


@pytest.mark.parametrize('which', ['uid','gid'])
def test_mismatched_identity_rejects_before_write(tmp_path, which):
    uid, gid = os.getuid(), os.getgid()
    with pytest.raises(ValueError, match='declared host runner'):
        check(tmp_path, uid+int(which=='uid'), gid+int(which=='gid'))
    assert not list(tmp_path.iterdir())


def test_probe_collision_preserves_existing_file(tmp_path):
    target = tmp_path/'pnc-write-probe'; target.write_text('original')
    with pytest.raises(FileExistsError): check(tmp_path, os.getuid(), os.getgid())
    assert target.read_text() == 'original'


def test_symlink_directory_is_rejected(tmp_path):
    target = tmp_path/'target'; target.mkdir()
    link = tmp_path/'link'; link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match='ordinary output directory'):
        check(link, os.getuid(), os.getgid())
    assert not list(target.iterdir())


def test_permission_error_retains_safe_identity_and_no_science(tmp_path, monkeypatch, capsys):
    original = Path.open
    def denied(path, *args, **kwargs):
        if path.name == 'pnc-write-probe': raise PermissionError('test denial')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', denied)
    with pytest.raises(PermissionError): check(tmp_path, os.getuid(), os.getgid())
    value = json.loads(capsys.readouterr().out)
    assert not value['writeable'] and value['native_calls'] == value['scientific_imports'] == 0
