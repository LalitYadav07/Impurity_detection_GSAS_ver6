"""Public invented installed-v4 regression; no experimental input or fits."""
import pytest
import os
from pathlib import Path
pytest.importorskip("GSASII.GSASIIscriptable")
import pxc_powder_control as control


def test_installed_pxc_profiles_and_triclinic_nuclear_derivatives(tmp_path):
    output=Path(os.environ.get('PXC_NATIVE_OUTPUT',str(tmp_path/'pxc-production')))
    result=control.run(output)
    assert result["passed"], result
    assert len(result["direct"])==7 and len(result["triclinic"])==2
    assert result["counts"]["SF_entered"]==251
    assert result["counts"]["derivative_entered"]==4
    assert result["counts"]["profile_entered"]==4
