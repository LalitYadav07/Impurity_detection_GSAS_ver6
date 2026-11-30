from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import pytest
from verify_installed_ranking_ui import MODULES,FOCUS,sources,focused
import verify_installed_ranking_ui as installed


def fixture(tmp_path):
    expected=tmp_path/'expected';actual=tmp_path/'installed';expected.mkdir();actual.mkdir()
    for name in MODULES:
        for root in (expected,actual):(root/(name+'.py')).write_text(name)
    def load(name):return SimpleNamespace(__file__=str(actual/(name.rsplit('.',1)[-1]+'.py')))
    return expected,actual,load


def test_installed_sources_are_byte_bound_to_separate_expected_mount(tmp_path):
    expected,actual,load=fixture(tmp_path)
    assert set(sources(expected,actual,load))==set(MODULES)
    (actual/(MODULES[0]+'.py')).write_text('stale')
    with pytest.raises(ValueError):sources(expected,actual,load)


def test_expected_source_cannot_shadow_installed_import(tmp_path):
    expected,actual,load=fixture(tmp_path)
    with pytest.raises(ValueError):sources(expected,actual,lambda n:SimpleNamespace(__file__=str(expected/(n.rsplit('.',1)[-1]+'.py'))))
    with pytest.raises(ValueError):sources(expected,expected,load)


def junit(tmp_path,*,count=144,duplicate=False,bad=None):
    root=ET.Element('testsuites');suite=ET.SubElement(root,'testsuite')
    for i in range(count):
        row=ET.SubElement(suite,'testcase',classname=sorted(FOCUS)[i%3],name='test_'+str(i if not duplicate else i%3))
        if bad and i==0:ET.SubElement(row,bad)
    ET.SubElement(suite,'testcase',classname='unrelated',name='extra')
    path=tmp_path/'tests.xml';ET.ElementTree(root).write(path);return path


def test_focus_is_checked_without_repeating_existing_suite(tmp_path):
    assert focused(junit(tmp_path))['passed']==144


@pytest.mark.parametrize('kwargs',[dict(count=143),dict(duplicate=True),dict(bad='skipped'),dict(bad='failure'),dict(bad='error')])
def test_incomplete_or_nonpassing_focus_is_rejected(tmp_path,kwargs):
    with pytest.raises(ValueError):focused(junit(tmp_path,**kwargs))


@pytest.mark.parametrize('actual',['0.7.68','0.7.69'])
def test_installed_package_version_matches_release_before_source_checks(tmp_path,monkeypatch,actual):
    output=tmp_path/'provenance.json'
    calls=[]
    monkeypatch.setattr(installed.importlib.metadata,'version',lambda name:actual)
    monkeypatch.setattr(installed,'sources',lambda *args:calls.append(args)or {})
    monkeypatch.setenv('RADAR_RELEASE_SHA','a'*40)
    monkeypatch.setenv('RADAR_IMAGE_ID','sha256:'+'b'*64)
    monkeypatch.setattr(installed.sys,'argv',['verify','provenance','--expected',str(tmp_path),
        '--version','0.7.69','--output',str(output)])
    if actual=='0.7.68':
        with pytest.raises(ValueError,match='Exact image/version/source provenance required'):
            installed.main()
        assert not calls and not output.exists()
    else:
        installed.main()
        assert len(calls)==1
        assert installed.json.loads(output.read_text())['version']=='0.7.69'
