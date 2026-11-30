"""Atomic progress publication race regressions; no science or subprocesses."""
from pathlib import Path

import pytest

import pnc_timing_driver as d


def test_two_pass_stat_race_reproduced_and_single_snapshot_avoids_it(tmp_path,monkeypatch):
    temporary=tmp_path/'PROGRESS.json.tmp';target=tmp_path/'PROGRESS.json'
    temporary.write_text('new');target.write_text('old')
    original=Path.stat;calls=[]
    def racing_stat(path,*args,**kwargs):
        value=original(path,*args,**kwargs);calls.append((path,kwargs.get('follow_symlinks',True)))
        if path==temporary and kwargs.get('follow_symlinks',True):temporary.replace(target)
        return value
    monkeypatch.setattr(Path,'stat',racing_stat)
    # Reproduce the old inventory-then-stat behavior against a real rename.
    with pytest.raises(FileNotFoundError):
        files=[p for p in tmp_path.rglob('*') if p.is_file()]
        sum(p.stat().st_size for p in files)
    temporary.write_text('new');calls.clear()
    assert d.retention(tmp_path)==dict(files=2,bytes=6)
    file_calls=[x for x in calls if x[0] in (temporary,target)]
    assert len(file_calls)==2 and all(not follow for _,follow in file_calls)


def test_known_temporary_disappearing_during_lstat_is_allowed(tmp_path,monkeypatch):
    temporary=tmp_path/'PROGRESS.json.tmp';target=tmp_path/'PROGRESS.json'
    temporary.write_text('new');target.write_text('old')
    original=Path.lstat
    def renamed(path,*args,**kwargs):
        if path==temporary and temporary.exists():temporary.replace(target)
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'lstat',renamed)
    assert d.retention(tmp_path)==dict(files=1,bytes=3)
    assert target.read_text()=='new'


def test_missing_stable_output_is_not_ignored(tmp_path,monkeypatch):
    stable=tmp_path/'curves.npy';stable.write_bytes(b'123')
    original=Path.lstat
    def missing(path,*args,**kwargs):
        if path==stable:raise FileNotFoundError(str(path))
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'lstat',missing)
    with pytest.raises(FileNotFoundError):d.retention(tmp_path)


def test_unknown_temporary_missing_and_existing_link_remain_errors(tmp_path,monkeypatch):
    unknown=tmp_path/'unknown.json.tmp';unknown.write_bytes(b'x')
    original=Path.lstat
    def missing(path,*args,**kwargs):
        if path==unknown:raise FileNotFoundError(str(path))
        return original(path,*args,**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path,'lstat',missing)
        with pytest.raises(FileNotFoundError):d.retention(tmp_path)
    unknown.unlink();(tmp_path/'link').symlink_to('/dev/null')
    with pytest.raises(ValueError,match='symbolic'):d.retention(tmp_path)
