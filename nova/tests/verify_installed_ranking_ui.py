"""Installed-image source and existing-suite evidence; never imports model weights."""
from pathlib import Path
import argparse,hashlib,importlib,importlib.metadata,json,os,re,sys
import xml.etree.ElementTree as ET

MODULES=('preparation_ranking_summary','preparation_labels','preparation_training_record','preparation_ui')
FOCUS={'test_preparation_ranking_summary','test_preparation_training_record','test_preparation_labels'}


def sources(expected,installed,importer=importlib.import_module):
    expected=Path(expected).resolve();installed=Path(installed).resolve()
    if expected==installed:raise ValueError('Expected sources must be separate from installed modules')
    result={}
    for name in MODULES:
        actual=Path(importer('radar_pd_nova.'+name).__file__)
        reference=expected/(name+'.py')
        if actual.is_symlink()or reference.is_symlink()or actual.resolve()!=installed/(name+'.py'):
            raise ValueError('UI module did not load from the installed image')
        raw=actual.read_bytes();digest=hashlib.sha256(raw).hexdigest()
        if digest!=hashlib.sha256(reference.read_bytes()).hexdigest():raise ValueError('Installed UI source differs')
        result[name]=dict(path=str(actual.resolve()),bytes=len(raw),sha256=digest)
    return result


def focused(xml):
    xml=Path(xml)
    if not 0<xml.stat().st_size<=32*1024**2:raise ValueError('Bounded JUnit receipt required')
    cases=[c for c in ET.parse(xml).findall('.//testcase')if c.get('classname','').rsplit('.',1)[-1]in FOCUS]
    identities=[(c.get('classname'),c.get('name'))for c in cases]
    present={c.get('classname','').rsplit('.',1)[-1]for c in cases}
    if (len(cases)!=142 or len(set(identities))!=142 or present!=FOCUS
            or any(c.find(k)is not None for c in cases for k in('failure','error','skipped'))):
        raise ValueError('The existing suite must contain all142 unique passing UI cases')
    return dict(passed=142,failed=0,skipped=0,xml_sha256=hashlib.sha256(xml.read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='mode',required=True)
    a=s.add_parser('provenance');a.add_argument('--expected',type=Path,required=True);a.add_argument('--version',required=True);a.add_argument('--output',type=Path,required=True)
    a=s.add_parser('junit');a.add_argument('--xml',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.mode=='provenance':
        import numpy,pytest
        version=importlib.metadata.version('radar-pd-nova')
        release=os.environ.get('RADAR_RELEASE_SHA','');image=os.environ.get('RADAR_IMAGE_ID','')
        if version!=a.version or not re.fullmatch('[0-9a-f]{40}',release)or not re.fullmatch('sha256:[0-9a-f]{64}',image):raise ValueError('Exact image/version/source provenance required')
        result=dict(version=version,release_sha=release,image_id=image,python=sys.version,
            numpy=numpy.__version__,pytest=pytest.__version__,
            modules=sources(a.expected,'/src/src/radar_pd_nova'))
    else:result=focused(a.xml)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n');print(json.dumps(result,sort_keys=True))


if __name__=='__main__':main()
