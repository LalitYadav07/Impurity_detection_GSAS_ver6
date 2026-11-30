"""The separately packaged UI displays the actual worker's unavailable reason."""
import pytest

from gpx_recipe.preparation.structural_ranking_result import validate
from radar_pd_nova.structural_ranking_labels import describe
from test_structural_no_change_advisory import worker_unavailable_case


@pytest.mark.parametrize('compatible',[True,False])
def test_worker_unavailable_reason_is_rendered(tmp_path,monkeypatch,compatible):
    result,protocol,checked,reason=worker_unavailable_case(tmp_path,monkeypatch,compatible)
    validate(result,protocol)
    rendered=describe(result)
    assert rendered==result['reason']
    if compatible:
        assert reason in rendered
        assert checked.index('physical_context')<checked.index('observed')<checked.index('rank')
    else:
        assert 'Prepared bank profile differs'in rendered
        assert 'no difference'not in rendered
        assert 'rank'not in checked and 'observed'not in checked
