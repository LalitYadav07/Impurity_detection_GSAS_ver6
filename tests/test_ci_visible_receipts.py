"""Required release receipts must survive the default artifact uploader."""
from pathlib import Path, PurePosixPath
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ('publish-nova-to-ghcr.yaml',
     'Verify packaged experiment preparation and structural Live controls',
     'Retain installed UI provenance and test receipts'),
    ('publish-ndip-to-ghcr.yaml',
     'Verify installed fixed-cell preparation helpers',
     'Retain installed NDIP helper receipts'),
    *[(name, 'Inspect native CW capability with bounded parity check',
       'Retain native CW capability evidence') for name in (
           'publish-nova-to-ghcr.yaml', 'publish-models-to-ghcr.yaml',
           'publish-ndip-to-ghcr.yaml')],
]


def step(text, name):
    matches = re.findall(
        r'^      - name: ' + re.escape(name) + r'\n(.*?)(?=^      - |\Z)',
        text, flags=re.M | re.S)
    assert len(matches) == 1, name
    return matches[0]


@pytest.mark.parametrize('workflow,producer_name,uploader_name', CASES)
def test_required_receipt_directory_is_visible_and_matches_producer(
        workflow, producer_name, uploader_name):
    text = (ROOT / '.github/workflows' / workflow).read_text()
    producer = step(text, producer_name)
    uploader = step(text, uploader_name)
    matches = re.findall(r'^          path: (.+)$', uploader, flags=re.M)
    assert len(matches) == 1
    directory = matches[0].strip().rstrip('/')
    path = PurePosixPath(directory)
    assert path.parts and not path.is_absolute()
    assert all(not part.startswith('.') for part in path.parts)
    assert str(path) == directory
    assert 'mkdir -p ' + directory in producer
    assert '"$PWD/' + directory + ':/receipts"' in producer
    assert 'if: always()' in uploader
    assert 'uses: actions/upload-artifact@v4' in uploader
    assert 'if-no-files-found: error' in uploader
    assert 'include-hidden-files: true' not in uploader
