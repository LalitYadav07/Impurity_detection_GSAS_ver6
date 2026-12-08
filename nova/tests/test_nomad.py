"""Synthetic format/identity fixtures, never private facility event data."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from radar_pd_nova import nomad, nomad_metadata
from radar_pd_nova.nomad_controller import (NomadExperimentSettings, NomadWatchController, preflight_nomad_experiment)
from radar_pd_nova.powgen_watch import WatchDefinition, WatchState, WatchedRun, discover_from_listing, LIVE_STATE_SCHEMA
from radar_pd_nova.models import AnalysisConfig, RunRecord, RunStatus


def profile(bank=1,difc=9910.54,angle=152.57):
    return f'''#Bank {bank}: GSAS-II instrument parameter file
Type:PNT
Bank:{bank}.0
difC:{difc}
difA:0
difB:0
Zero:0
2-theta:{angle}
fltPath:20.5
alpha:0.1
beta-0:0.01
beta-1:0.01
beta-q:0.01
sig-0:1
sig-1:1
sig-2:1
sig-q:0
X:0
Y:0
'''


@pytest.fixture
def source(tmp_path, monkeypatch):
    # This format/calibration fixture has no facility NeXus companion. Its
    # synthetic source identity is independent of the display title/formula.
    monkeypatch.setattr(nomad_metadata.NomadSampleIndex, 'identity',
        lambda self, run: {'sample_id':'synthetic-Si', 'identity_status':'resolved'})
    path=tmp_path/'NOM_42.gsa'
    text='Sample Run: 42 Wavelength: 1.5 A\n# Synthetic standard\n# 6 Histograms\n# Instrument: Dummy\n# with Y multiplied by the bin widths.\n'
    for i,(difc,angle) in enumerate([(1428.82,15.31),(2861.51,31.2),(5606.56,66.25),(9041.71,118.28),(9910.54,152.57),(836.207,9.17)],1):
        text+=f'# Total flight path 20.5m, tth {angle}deg, DIFC {difc}\nBANK {i} 2 2 SLOG 1000 1100 .0008 0 FXYE\n1000 {-i}.5 0.1\n1100 {i}.25 0.2\n'
    path.write_text(text)
    path.with_suffix('.json').write_text(json.dumps({'Instrument':'NOMAD','Sample':{'Runs':'42','Material':'Si','DummyInfo':False},'Calibration':{'Filename':'/SNS/NOM/shared/calibration/reference.h5'},'Environment':{'Name':'InAir','Container':'PAC06'}}))
    return path


@pytest.fixture
def supplied(tmp_path):
    p=tmp_path/'test.instprm';p.write_text(profile());return p


def test_nonfirst_bank_staging_preserves_observations_and_uncertainties(source,supplied,tmp_path):
    setup=nomad.inspect_reduced_setup(source)
    data,inst,receipt=nomad.stage_bank(source,setup,5,supplied,1,tmp_path/'out',acknowledged=True)
    assert receipt['source_bank']==5 and receipt['profile_bank']==1 and receipt['staged_bank']==1
    assert b'1000 -5.5 0.1\n1100 5.25 0.2\n' in data.read_bytes()
    assert b'1000 -1.5' not in data.read_bytes()
    assert '# 1 Histograms' in data.read_text()
    assert 'DIFC 9910.54' in data.read_text() and 'DIFC 1428.82' not in data.read_text()
    assert 'Bank:1.0' in inst.read_text()
    assert receipt['numeric_sha256']==setup.banks[4].numeric_sha256
    assert setup.warnings==()  # Instrument: Dummy is an export convention, not DummyInfo.


def test_shared_numeric_parser_normalizes_padding_but_rejects_different_run_evidence(source):
    source.write_text(source.read_text().replace('Sample Run: 42', 'Sample Run: 00042'))
    sidecar=source.with_suffix('.json');record=json.loads(sidecar.read_text())
    record['Sample']['Runs']='00042';sidecar.write_text(json.dumps(record))
    assert nomad.inspect_reduced_setup(source).run_number==42
    record['Sample']['Runs']='42';sidecar.write_text(json.dumps(record))
    assert nomad.inspect_reduced_setup(source).run_number==42
    record['Sample']['Runs']='43';sidecar.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='summed or differs'):
        nomad.inspect_reduced_setup(source)


def test_verbose_nomad_header_keeps_comparison_receipt_in_the_bounded_prefix(source,supplied,tmp_path):
    source.write_text(source.read_text().replace('# Synthetic standard\n','# Synthetic standard\n'+'# facility comment\n'*70))
    setup=nomad.inspect_reduced_setup(source)
    data,_,_=nomad.stage_bank(source,setup,5,supplied,1,tmp_path/'out',acknowledged=True)
    marker=next(line for line in data.read_text().splitlines()[:64]if line.startswith('# RADAR-PD input provenance: '))
    receipt=json.loads(marker.split(': ',1)[1])
    assert receipt['source_bank']==5 and receipt['reduction_family']=='NOMAD individual GSAS/SLOG'


def test_invalid_unused_bank_does_not_rewrite_or_block_selected_bank(source,supplied,tmp_path):
    source.write_text(source.read_text().replace('1100 1.25 0.2','1100 1.25 0'))
    with pytest.raises(ValueError,match='uncertainty'):
        nomad.inspect_reduced_setup(source)
    selected=nomad.inspect_reduced_setup(source,selected_bank=5)
    assert selected.banks[0].quality_errors and not selected.banks[4].quality_errors
    data,_,_=nomad.stage_bank(source,selected,5,supplied,1,tmp_path/'valid-bank',acknowledged=True)
    assert b'1000 -5.5 0.1\n1100 5.25 0.2\n' in data.read_bytes()
    with pytest.raises(ValueError,match='uncertainty'):
        nomad.inspect_reduced_setup(source,selected_bank=1)
    with pytest.raises(ValueError,match='invalid numerical'):
        nomad.validate_profile(selected,1,supplied,1,acknowledged=True)


def test_invalid_record_reports_affected_bank_count_and_values(source,supplied):
    source.write_text(source.read_text().replace('1100 5.25 0.2','1100 5.25 0'))
    setup=nomad.inspect_reduced_setup(source,inventory_only=True)
    with pytest.raises(ValueError) as caught:
        nomad.validate_profile(setup,5,supplied,1,acknowledged=True)
    message=str(caught.value)
    assert 'physical bank 5' in message and '1 invalid numeric record' in message
    assert 'record 2' in message and 'uncertainty=0' in message


def test_nomad_preflight_classifies_invalid_numeric_fields_without_removing_records(source,supplied,monkeypatch):
    source.write_text(source.read_text().replace(
        '1000 -5.5 0.1\n1100 5.25 0.2\n',
        'nan inf 0\n1100 5.25 0\n'))
    monkeypatch.setattr(WatchDefinition,'source_directory',property(lambda self:str(source.parent)))
    monkeypatch.setattr('radar_pd_nova.nomad_controller.read_nomad_scan_metadata',lambda *a:{})
    result=preflight_nomad_experiment('IPTS-1',selected_banks=(5,),profile_path=supplied,
        profile_bank=1,profile_acknowledged=True)
    assert not result['ready'] and result['preflight_errors']
    message=result['preflight_errors'][0]
    assert 'NOM_42' in message and 'Run 42' in message and 'physical bank 5' in message
    assert '2 invalid numeric record(s)' in message
    assert 'coordinates=1, intensity=1, uncertainty=2' in message
    assert 'first is record 1 (coordinates, intensity, uncertainty;' in message
    assert 'no records are deleted automatically' in message


def test_malformed_and_numeric_errors_are_both_reported_for_selected_bank(source):
    source.write_text(source.read_text().replace(
        '1000 -5.5 0.1\n1100 5.25 0.2\n', 'not-a-number 1\nnan 5.25 0\n'))
    before=source.read_bytes()
    with pytest.raises(ValueError) as caught:
        nomad.inspect_reduced_setup(source,selected_bank=5)
    message=str(caught.value)
    assert '1 malformed FXYE record(s)' in message and 'first is record 1' in message
    assert '1 invalid numeric record(s)' in message and 'first is record 2' in message
    assert 'coordinates=1' in message and 'uncertainty=1' in message
    assert source.read_bytes()==before


def test_explicit_battery_staging_records_invalid_count_bins_and_preserves_source(source,supplied,tmp_path):
    source.write_text(source.read_text().replace('1100 5.25 0.2','1100 nan 0'))
    original=source.read_bytes();setup=nomad.inspect_reduced_setup(source,inventory_only=True)
    with pytest.raises(ValueError,match='invalid numerical'):
        nomad.stage_bank(source,setup,5,supplied,1,tmp_path/'rejected',acknowledged=True)
    data,_,receipt=nomad.stage_bank(source,setup,5,supplied,1,tmp_path/'staged',acknowledged=True,allow_invalid_counts=True)
    assert source.read_bytes()==original
    assert receipt['invalid_count_bins']==[{'record_index':1,'intensity':'nan','uncertainty':'0'}]
    assert receipt['source_numeric_sha256']==setup.banks[4].numeric_sha256
    assert receipt['numeric_sha256']!=receipt['source_numeric_sha256']
    assert b'1000 -5.5 0.1\n1100 0 1\n' in data.read_bytes()


def test_invalid_count_policy_cannot_hide_invalid_coordinates(source,supplied,tmp_path):
    source.write_text(source.read_text().replace('1100 5.25 0.2','nan 5.25 0.2'))
    setup=nomad.inspect_reduced_setup(source,inventory_only=True)
    with pytest.raises(ValueError,match='TOF coordinates'):
        nomad.stage_bank(source,setup,5,supplied,1,tmp_path/'staged',acknowledged=True,allow_invalid_counts=True)


def test_preflight_invalid_selected_bank_keeps_alternatives_visible(source,supplied,monkeypatch):
    source.write_text(source.read_text().replace('1100 1.25 0.2','1100 1.25 0'))
    monkeypatch.setattr(WatchDefinition,'source_directory',property(lambda self:str(source.parent)))
    monkeypatch.setattr('radar_pd_nova.nomad_controller.read_nomad_scan_metadata',lambda *a:{})
    args=dict(profile_path=supplied,profile_bank=1,profile_acknowledged=True)
    blocked=preflight_nomad_experiment('IPTS-1',selected_banks=(1,),**args)
    assert not blocked['ready'] and blocked['available_banks']==[1,2,3,4,5,6]
    assert blocked['bank_details'][0]['quality_errors']
    assert not blocked['bank_details'][4]['quality_errors']
    allowed=preflight_nomad_experiment('IPTS-1',selected_banks=(5,),**args)
    assert allowed['ready']


def test_unicode_sample_titles_and_profile_comments_are_preserved(source,supplied,tmp_path):
    source.write_text(source.read_text().replace('Synthetic standard','α-Al₂O₃ — synthetic'))
    supplied.write_text(profile().replace('Type:PNT','# Résolution — synthetic\nType:PNT'))
    setup=nomad.inspect_reduced_setup(source)
    data,inst,_=nomad.stage_bank(source,setup,5,supplied,1,tmp_path/'unicode',acknowledged=True)
    assert 'α-Al₂O₃ — synthetic' in data.read_text()
    assert 'Résolution — synthetic' in inst.read_text()


def test_modern_product_uses_sibling_input_json(source,tmp_path):
    data=tmp_path/'multi_banks/GSAS/NOM_42.gsa';data.parent.mkdir(parents=True)
    side=tmp_path/'multi_banks/Input/NOM_42.json';side.parent.mkdir()
    data.write_bytes(source.read_bytes());side.write_bytes(source.with_suffix('.json').read_bytes())
    setup=nomad.inspect_reduced_setup(data)
    assert setup.sidecar_path==str(side) and not setup.warnings


@pytest.mark.parametrize('bank,difc,angle',[(2,2837.58510543,31.),(3,5743.19050836,65.)])
def test_calibrated_profiles_are_not_confused_with_nominal_export_geometry(source,tmp_path,bank,difc,angle):
    supplied=tmp_path/'calibrated.instprm';supplied.write_text(profile(bank,difc,angle))
    setup=nomad.inspect_reduced_setup(source)
    data,inst,receipt=nomad.stage_bank(source,setup,bank,supplied,bank,tmp_path/'out',acknowledged=True)
    assert receipt['nominal_geometry_notice']
    assert f'difC:{difc}' in inst.read_text()
    assert 'nomad_profile_nominal_geometry_offset' in data.read_text()
    # A profile from another physical bank is still rejected.
    wrong=tmp_path/'wrong.instprm';wrong.write_text(profile(bank,difc*1.1,angle))
    with pytest.raises(ValueError,match='DIFC'):
        nomad.validate_profile(setup,bank,wrong,bank,acknowledged=True)


@pytest.mark.parametrize('change,message',[
    (lambda s:s.replace('1100 5.25 0.2','900 5.25 0.2'),'increase'),
    (lambda s:s.replace('1100 5.25 0.2','1100 5.25 0'),'uncertainty'),
    (lambda s:s.replace('1100 5.25 0.2','1100 nan 0.2'),'Nonfinite'),
    (lambda s:s.replace('1100 5.25 0.2\n',''),'truncated'),
    (lambda s:s.replace('BANK 5','BANK 4'),'duplicate'),
    (lambda s:s.replace('Sample Run: 42','Sample Run: 43'),'disagree'),
    (lambda s:s.replace('FXYE','STD'),'FXYE'),
])
def test_malformed_or_partial_banks_block(source,change,message):
    source.write_text(change(source.read_text()))
    with pytest.raises(ValueError,match=message):nomad.inspect_reduced_setup(source)


def test_profile_mapping_is_explicit_not_ordinal(source,supplied):
    setup=nomad.inspect_reduced_setup(source)
    supplied.write_text(profile(2,2861.51,31.2)+profile(5))
    nomad.validate_profile(setup,5,supplied,5,acknowledged=True)
    with pytest.raises(ValueError,match='DIFC'):nomad.validate_profile(setup,5,supplied,2,acknowledged=True)
    with pytest.raises(ValueError,match='ordinal'):nomad.validate_profile(setup,5,supplied,1,acknowledged=True)
    with pytest.raises(ValueError,match='Confirm'):nomad.validate_profile(setup,5,supplied,5)


def test_ambiguous_and_incomplete_profiles_block(supplied):
    supplied.write_text(profile()+profile())
    with pytest.raises(ValueError,match='Duplicate'):nomad.profile_blocks(supplied)
    supplied.write_text(profile().replace('sig-0:1\n',''))
    with pytest.raises(ValueError,match='complete'):nomad.profile_blocks(supplied)


def test_profile_errors_identify_field_and_physical_to_profile_mapping(source, supplied):
    setup = nomad.inspect_reduced_setup(source)
    supplied.write_text(profile(7, 11000, 152.57))
    with pytest.raises(ValueError) as caught:
        nomad.validate_profile(setup, 5, supplied, 7, acknowledged=True)
    message = str(caught.value)
    assert 'physical bank 5 → profile Bank 7' in message
    assert '9910.54' in message and '11000' in message and 'limit 5%' in message
    with pytest.raises(ValueError, match='available labels: 7'):
        nomad.validate_profile(setup, 5, supplied, 1, acknowledged=True)
    supplied.write_text(profile().replace('sig-0:1\n', ''))
    with pytest.raises(ValueError, match='missing: sig-0'):
        nomad.profile_blocks(supplied)
    supplied.write_text(profile().replace('sig-0:1', 'sig-0:bad'))
    with pytest.raises(ValueError, match="parameter 'sig-0' is not numeric"):
        nomad.profile_blocks(supplied)
    supplied.write_text(profile(7, 9910.54, 160))
    with pytest.raises(ValueError, match='difference.*limit 5°'):
        nomad.validate_profile(setup, 5, supplied, 7, acknowledged=True)


@pytest.mark.parametrize('which',['data','sidecar','profile'])
def test_changed_scientific_inputs_cannot_silently_stage(source,supplied,tmp_path,which):
    setup=nomad.inspect_reduced_setup(source)
    target={'data':source,'sidecar':source.with_suffix('.json'),'profile':supplied}[which]
    if which=='profile':target.write_text(profile(difc=20000))
    else:target.write_text(target.read_text()+'\n')
    with pytest.raises(ValueError):nomad.stage_bank(source,setup,5,supplied,1,tmp_path/'out',acknowledged=True)


def test_summed_input_and_placeholder_corrections_are_distinct(source):
    side=source.with_suffix('.json');x=json.loads(side.read_text())
    x['Sample']['Runs']='41-42';side.write_text(json.dumps(x))
    with pytest.raises(ValueError,match='summed'):nomad.inspect_reduced_setup(source)
    x['Sample'].update(Runs='42',DummyInfo=True,PushPositiveLevel=100)
    side.write_text(json.dumps(x));setup=nomad.inspect_reduced_setup(source)
    assert len(setup.warnings)==2


def test_discovery_ignores_summed_pdf_unnormalized_and_nested_products(tmp_path):
    for name in ('NOM_42.gsa','NOM_Si_summed.gsa','NOM_42.xye','NOM_42.gofr'): (tmp_path/name).write_text('')
    (tmp_path/'nested').mkdir();(tmp_path/'nested/NOM_43.gsa').write_text('')
    assert [Path(r['path']).name for r in nomad.directory_listing(tmp_path)]==['NOM_42.gsa']
    for folder in ('shared/autoreduce/multi_banks/GSAS_unnorm','shared/autoreduce/single_bank'):
        with pytest.raises(ValueError):WatchDefinition('IPTS-1',folder,'h','c','p',instrument='NOM')


def test_named_idl_families_are_explicit_bounded_source_choices(tmp_path,monkeypatch):
    valid=('autoNOM','autoNOM_old','autoMTS_test','manuNOM_case')
    for family in (*valid,'unrelated','autoNOM_bad'):
        (tmp_path/'shared'/family/('GSAS_unnorm' if family=='autoNOM_bad' else 'GSAS')).mkdir(parents=True)
    (tmp_path/'shared/autoreduce').mkdir()
    monkeypatch.setattr(nomad,'source_directory',lambda ipts,folder:tmp_path/folder)
    options=nomad.source_options('IPTS-1')
    assert {r['value'] for r in options}=={'shared/autoreduce',*(f'shared/{n}/GSAS' for n in valid)}
    for family in valid:
        assert WatchDefinition('IPTS-1',f'shared/{family}/GSAS','h','c','p',instrument='NOM')
    for folder in ('shared/autoNOM/GSAS_unnorm','shared/autoNOM/../GSAS','shared/autoNOM/GSAS/subfolder','shared/unrelated/GSAS'):
        with pytest.raises(ValueError):
            WatchDefinition('IPTS-1',folder,'h','c','p',instrument='NOM')


def test_idl_individual_file_preserves_selected_bank_and_source_family(source,supplied,tmp_path):
    original=source.read_text().replace('# Synthetic standard\n','# Synthetic standard\n# File generated by IDL:\n')
    legacy=source.with_name('NOM42tof.gsa');legacy.write_text(original)
    setup=nomad.inspect_reduced_setup(legacy,selected_bank=5)
    assert setup.run_number==42 and setup.source_family=='NOMAD IDL individual GSAS/SLOG'
    data,_,receipt=nomad.stage_bank(legacy,setup,5,supplied,1,tmp_path/'idl-staged',acknowledged=True)
    assert receipt['numeric_sha256']==setup.banks[4].numeric_sha256
    assert b'1000 -5.5 0.1\n1100 5.25 0.2\n' in data.read_bytes()
    marker=next(line for line in data.read_text().splitlines() if line.startswith('# RADAR-PD input provenance: '))
    assert json.loads(marker.split(': ',1)[1])['reduction_family']==setup.source_family
    assert setup.warnings  # No invented reduction/calibration provenance.
    legacy.write_text(original.replace('Sample Run: 42','Sample Run: 43'))
    with pytest.raises(ValueError,match='disagree'):
        nomad.inspect_reduced_setup(legacy)


def test_idl_discovery_does_not_mix_folders_or_accept_ambiguous_run_aliases():
    definition=WatchDefinition('IPTS-1','shared/autoNOM_test/GSAS','h','c','p',instrument='NOM')
    root=definition.source_directory
    rows=[{'path':root+'/NOM42tof.gsa','size':10,'modified_ns':1},
          {'path':root+'/NOM42tof_sum.gsa','size':10,'modified_ns':1},
          {'path':'/SNS/NOM/IPTS-1/shared/autoreduce/NOM_43.gsa','size':10,'modified_ns':1}]
    assert [r.run_id for r in discover_from_listing(definition,rows)]==['NOM_42']
    rows.append({'path':root+'/NOM_42.gsa','size':10,'modified_ns':1})
    with pytest.raises(ValueError,match='Multiple NOMAD'):
        discover_from_listing(definition,rows)


def test_latest_nomad_preflight_verifies_only_selected_initial_runs(source,supplied,monkeypatch):
    setup=nomad.inspect_reduced_setup(source)
    root='/SNS/NOM/IPTS-1/shared/autoreduce'
    monkeypatch.setattr(nomad,'directory_listing',lambda _: [
        {'path':root+f'/NOM_{n}.gsa','size':10,'modified_ns':1} for n in range(1,1001)])
    monkeypatch.setattr(nomad,'inspect_reduced_setup',lambda *args,**kwargs:setup)
    monkeypatch.setattr('radar_pd_nova.nomad_controller.read_nomad_scan_metadata',lambda *a:{})
    reads=[]
    def identity(run):
        reads.append(run.run_number)
        return {'sample_id':'A','identity_status':'resolved'}
    result=preflight_nomad_experiment('IPTS-1',selected_sample_ids=('A',),selected_banks=(5,),
        initial_backfill_limit=1,subfolder=nomad.LEGACY_FOLDER,sample_index=SimpleNamespace(identity=identity),
        profile_path=supplied,profile_bank=1,profile_acknowledged=True)
    assert result['ready'] and result['scan_count']==1 and result['latest_run']=='NOM_1000'
    assert set(reads)=={1000}


def test_missing_nomad_folder_reports_choices_without_reading_raw_identities(tmp_path,monkeypatch):
    from radar_pd_nova.nomad_controller import discover_nomad_samples
    monkeypatch.setattr(WatchDefinition,'source_directory',property(lambda self:str(tmp_path/'missing')))
    options=[{'title':'IDL reductions · autoNOM_test','value':'shared/autoNOM_test/GSAS'}]
    monkeypatch.setattr(nomad,'source_options',lambda _:options)
    result=discover_nomad_samples('IPTS-1',SimpleNamespace(inventory=lambda *a,**k:pytest.fail('Missing folder initiated raw reads')))
    assert result['source_unavailable'] and result['source_options'][0]['value']==options[0]['value']
    assert 'folder unavailable' in result['source_options'][0]['title']
    assert result['scan_count']==0


def test_watch_identity_is_scoped_to_beamline_and_recovery_preserves_it():
    definition=WatchDefinition('IPTS-1',nomad.MODERN_FOLDER,'h','c','p',instrument='NOM')
    rows=[{'path':definition.source_directory+'/NOM_42.gsa','size':10,'modified_ns':1},
          {'path':definition.source_directory+'/PG3_42.gsa','size':10,'modified_ns':1}]
    runs=discover_from_listing(definition,rows);assert [r.run_id for r in runs]==['NOM_42']
    state=WatchState('h',instrument='NOM');state.discovered[runs[0].run_id]=runs[0]
    assert state.contains(42)
    state.mark_submitted(42,'job')
    restored=WatchState.from_json(state.to_json())
    assert restored.schema==LIVE_STATE_SCHEMA and restored.submitted['NOM_42'].instrument=='NOM'
    with pytest.raises(ValueError):discover_from_listing(definition,rows,WatchState('h'))


def test_nomad_settings_require_one_bank_and_no_monochromatic_override():
    with pytest.raises(ValueError,match='one NOMAD'):NomadExperimentSettings('IPTS-1','h','c')
    with pytest.raises(ValueError,match='broadband'):NomadExperimentSettings('IPTS-1','h','c','1.5',selected_banks=(5,))
    s=NomadExperimentSettings('IPTS-1','h','c',selected_banks=(5,),profile_bank=1)
    assert s.definition().instrument=='NOM'
    assert s.definition().config_refs!=replace(s,profile_bank=2).definition().config_refs


def test_nomad_temperature_uses_selected_summary_and_explicit_units(tmp_path,monkeypatch):
    from radar_pd_nova.powgen_metadata import _Snapshot
    import h5py
    file=tmp_path/'metadata.h5';seen=[]
    with h5py.File(file,'w') as h:
        h.create_dataset('entry/run_number', data=[42])
        h.create_dataset('entry/experiment_identifier', data=[b'IPTS-1'])
        h.create_dataset('entry/sample/identifier', data=[b'123'])
        h.create_dataset('entry/DASlogs/SampleId/value', data=[123])
    mapping={
        '/entry/run_number':_Snapshot('run',text='42'),
        '/entry/experiment_identifier':_Snapshot('ipts',text='IPTS-1'),
        '/entry/sample/identifier':_Snapshot('id',text='123'),
        '/entry/DASlogs/SampleId/value':_Snapshot('id2',values=(123,)),
        '/entry/DASlogs/BL1B:SE:SelectSampleTemp/value_strings':_Snapshot('sensor',text='Cryostream'),
        '/entry/DASlogs/BL1B:SE:SampleTemp/average_value':_Snapshot('mean',values=(26.85,),unit='C'),
        '/entry/DASlogs/BL1B:SE:SampleTemp/minimum_value':_Snapshot('min',values=(26.8,),unit='C'),
        '/entry/DASlogs/BL1B:SE:SampleTemp/maximum_value':_Snapshot('max',values=(26.9,),unit='C'),
    }
    import radar_pd_nova.powgen_metadata as pm
    def read(path,field):seen.append(field);return mapping.get(field)
    monkeypatch.setattr(pm,'_h5dump_snapshot',read);monkeypatch.setattr(pm,'_h5py_snapshot',read)
    result=nomad_metadata.read_nomad_scan_metadata('IPTS-1',42,nexus_path=file)
    assert result['temperature']['value']==300 and result['temperature']['statistic']=='mean'
    assert result['temperature']['minimum']==299.95 and result['temperature_sensor']=='Cryostream'
    assert not any('levitator' in field.lower() or 'event' in field.lower() for field in seen)
    assert 'wavelength' not in result
    mapping['/entry/DASlogs/SampleId/value']=_Snapshot('bad',values=(124,))
    with h5py.File(file,'r+') as h:
        h['entry/DASlogs/SampleId/value'][0]=124
    result=nomad_metadata.read_nomad_sample_identity('IPTS-1',42,nexus_path=file)
    assert not result['sample_id'] and result['identity_warning']


class Galaxy:
    history_id='h'
    def __init__(self,text):self.text=text;self.documents={};self.snapshots=[];self.records=[];self.jobs=[]
    def load_text_document(self,key):return self.documents.get(key,self.text)
    def upload_document(self,path,**kw):self.documents['profile-hda']=Path(path).read_text();return 'profile-hda'
    def load_configuration_dataset(self,key):return AnalysisConfig(radiation='neutron',instrument_mode='tof',sample_elements=['Si'])
    def create_submission_snapshot(self,config,inputs,**kw):
        result=SimpleNamespace(config=config,inputs=inputs,**kw);self.snapshots.append(result);return result
    def submit_snapshot(self,s):
        result=RunRecord(uid='job',name=s.config.run_name,mode=s.config.mode,history_id='h',galaxy_job_id='job',status=RunStatus.QUEUED,config=s.config,inputs=s.inputs)
        self.jobs.append(result);return result
    def upload_json_document(self,payload,**kw):self.records.append(payload);return f'state-{len(self.records)}'
    def search_history_datasets(self,**kw):return [{'id':f'state-{i}'} for i in range(len(self.records),0,-1)]
    def load_json_document(self,key):return json.loads(json.dumps(self.records[int(key.split('-')[1])-1]))
    def recent_runs(self,**kw):return self.jobs


@pytest.mark.parametrize('bounded', [False, True])
def test_new_scan_interval_is_checked_before_any_submission(source, supplied, monkeypatch, bounded):
    """A wider arriving scan must not bypass the startup profile-domain gate."""
    monkeypatch.setattr(WatchDefinition, 'source_directory', property(lambda self: str(source.parent)))
    supplied.write_text(supplied.read_text().replace('sig-2:1', 'sig-2:-1'))
    source.write_text(source.read_text().replace('1100', '30000'))
    service = Galaxy(supplied.read_text())
    config = AnalysisConfig(radiation='neutron', instrument_mode='tof', sample_elements=['Si'],
                            **({'limits': (1000, 1100)} if bounded else {}))
    service.load_configuration_dataset = lambda key: config
    settings = NomadExperimentSettings('IPTS-1', 'h', 'c', instrument_profile_dataset_id='original',
        selected_banks=(5,), profile_bank=1, profile_acknowledged=True, initial_backfill_limit=1)
    controller = NomadWatchController(service, settings)
    controller._read_scan_metadata = lambda run: {}
    run = controller.discover(checkpoint=False)[0]
    if bounded:
        record = controller.launch_submission(run)
        assert len(service.jobs) == 1
        assert record.provenance['nomad_bank']['fit_domain']['native_limits'] == [1000, 1100]
        assert not record.provenance['nomad_bank']['fit_domain']['trimmed_lower']
    else:
        with pytest.raises(ValueError, match='Gaussian variance is non-positive'):
            controller.launch_submission(run)
        assert not service.jobs and not service.snapshots
        assert 'profile-hda' not in service.documents


def test_trial_discovery_stages_one_nomad_bank_without_checkpoint(source,supplied,monkeypatch):
    monkeypatch.setattr(WatchDefinition,'source_directory',property(lambda self:str(source.parent)))
    service=Galaxy(supplied.read_text())
    settings=NomadExperimentSettings('IPTS-1','h','c',instrument_profile_dataset_id='original',
        selected_banks=(5,),profile_bank=1,profile_acknowledged=True,initial_backfill_limit=1)
    controller=NomadWatchController(service,settings)
    controller._read_scan_metadata=lambda run:{}
    runs=controller.discover(checkpoint=False)
    assert [run.run_id for run in runs]==['NOM_42_BANK5']
    assert not service.records and not service.jobs
    record=controller.launch_submission(runs[0])
    assert len(service.jobs)==1 and not service.records
    assert record.provenance['nomad_bank']['source_bank']==5
    assert record.provenance['nomad_bank']['profile_bank']==1
    assert controller.resolver_version=='nomad-individual-bragg/v1'
    from radar_pd_nova.powgen_watch import build_submission_plan
    from hashlib import sha256
    run=runs[0];setup=run.scan_metadata['nomad_setup']
    legacy=sha256(json.dumps({'plan':build_submission_plan(controller.definition,run).idempotency_key,
        'data':setup['source_sha256'],'reduction':setup['sidecar_sha256']},sort_keys=True).encode()).hexdigest()
    assert controller._submission_identity(run)==legacy


def test_controller_submits_selected_bank_and_records_scientific_provenance(source,supplied,monkeypatch):
    monkeypatch.setattr(WatchDefinition,'source_directory',property(lambda self:str(source.parent)))
    service=Galaxy(supplied.read_text())
    settings=NomadExperimentSettings('IPTS-1','h','c',instrument_profile_dataset_id='original',
        selected_banks=(5,),profile_bank=1,profile_acknowledged=True)
    c=NomadWatchController(service,settings)
    c._read_scan_metadata=lambda run:{}
    runs=c.discover();assert [r.run_id for r in runs]==['NOM_42_BANK5']
    record=c.submit(runs[0]);snap=service.snapshots[0]
    assert snap.inputs.instrument=='NOM' and snap.inputs.bank=='5'
    assert b'1000 -5.5' in Path(snap.inputs.data_path).read_bytes()
    assert record.provenance['nomad_bank']['source_bank']==5
    assert service.records[-1]['watch']['instrument']=='NOM'
    assert service.records[-1]['watch']['nomad_profile_bank']==1
    assert c._profile_matches_watch(record,runs[0],'profile-hda')


def test_preflight_reports_corrections_and_requires_explicit_ack(source,supplied,monkeypatch):
    monkeypatch.setattr(WatchDefinition,'source_directory',property(lambda self:str(source.parent)))
    monkeypatch.setattr('radar_pd_nova.nomad_controller.read_nomad_scan_metadata',lambda *a:{})
    side=source.with_suffix('.json');x=json.loads(side.read_text());x['Sample']['DummyInfo']=True;side.write_text(json.dumps(x))
    args=dict(selected_banks=(5,),profile_path=supplied,profile_bank=1,profile_acknowledged=True)
    blocked=preflight_nomad_experiment('IPTS-1',**args)
    assert not blocked['ready'] and blocked['quality_notices']
    allowed=preflight_nomad_experiment('IPTS-1',allow_exploratory=True,**args)
    assert allowed['ready'] and allowed['analysis_count']==1


@pytest.mark.parametrize('changed',['calibration','environment','geometry'])
def test_checkpoint_recovery_preserves_mapping_and_calibration_guard(source,supplied,monkeypatch,changed):
    monkeypatch.setattr(WatchDefinition,'source_directory',property(lambda self:str(source.parent)))
    service=Galaxy(supplied.read_text())
    settings=NomadExperimentSettings('IPTS-1','h','c',instrument_profile_dataset_id='original',
        selected_banks=(5,),profile_bank=1,profile_acknowledged=True)
    first=NomadWatchController(service,settings);first._read_scan_metadata=lambda run:{}
    first.submit(first.discover()[0])
    restored=NomadWatchController(service,settings);restored._read_scan_metadata=lambda run:{}
    assert restored.restore_latest_state()
    assert 'NOM_42_BANK5' in restored.state.submitted
    assert restored._manual_setup_signature==first._manual_setup_signature
    assert not restored.discover() and not service.snapshots[1:]
    assert not NomadWatchController(service,replace(settings,profile_bank=2)).restore_latest_state()
    assert not NomadWatchController(service,replace(settings,main_cif_dataset_id='another-phase')).restore_latest_state()
    next_source=source.with_name('NOM_43.gsa')
    text=source.read_text().replace('Sample Run: 42','Sample Run: 43')
    if changed=='geometry':text=text.replace('DIFC 9910.54','DIFC 9911.54')
    next_source.write_text(text)
    side=json.loads(source.with_suffix('.json').read_text())
    side['Sample']['Runs']='43'
    if changed=='calibration':side['Calibration']['Filename']='another-calibration.h5'
    if changed=='environment':side['Environment']['Name']='Furnace'
    next_source.with_suffix('.json').write_text(json.dumps(side))
    run=restored.discover()[0]
    with pytest.raises(ValueError,match='calibration'):
        restored._prepare_run(run)


def test_completed_watch_recovers_its_display_profile_without_resubmitting(source,supplied,monkeypatch):
    from radar_pd_nova.transition_coordinate_mapping import mapped_calibration
    monkeypatch.setattr(WatchDefinition,'source_directory',property(lambda self:str(source.parent)))
    service=Galaxy(supplied.read_text())
    settings=NomadExperimentSettings('IPTS-1','h','c',instrument_profile_dataset_id='original',
        selected_banks=(5,),profile_bank=1,profile_acknowledged=True)
    first=NomadWatchController(service,settings);first._read_scan_metadata=lambda run:{}
    run=first.discover()[0];first.submit(run)
    first.state.mark_completed(run.run_id,['final-gpx'],galaxy_job_id='job');first.persist_state()
    calls=[];original=service.load_text_document
    service.load_text_document=lambda identifier:(calls.append(identifier),original(identifier))[1]
    restored=NomadWatchController(service,settings);restored._read_scan_metadata=lambda run:{}
    assert restored.restore_latest_state()
    calibration=mapped_calibration({'run_id':run.run_id,'bank':5,'instrument':'NOM'},restored,{})
    assert calibration.difc==9910.54 and calibration.profile_bank==1 and calibration.source_bank==5
    assert calls==['original'] and len(service.snapshots)==1
    assert len(restored.state.completed)==1 and not restored.state.submitted
    completed=restored.state.completed[run.run_id]
    for field,value,message in [('source_bank',4,'physical bank'),
                                ('profile_bank',2,'Bank label'),
                                ('profile_sha256','0'*64,'analysis receipt')]:
        receipt=dict(completed.scan_metadata['nomad_bank_provenance'])
        receipt[field]=value
        restored.state.completed[run.run_id]=replace(completed,
            scan_metadata={**completed.scan_metadata,'nomad_bank_provenance':receipt})
        with pytest.raises(ValueError,match=message):
            mapped_calibration({'run_id':run.run_id,'bank':5,'instrument':'NOM'},restored,{})
    restored.state.completed[run.run_id]=completed


def test_saved_nomad_profile_unavailable_keeps_completed_results_readable(source,supplied,monkeypatch):
    from radar_pd_nova.transition_coordinate_mapping import mapped_calibration
    monkeypatch.setattr(WatchDefinition,'source_directory',property(lambda self:str(source.parent)))
    service=Galaxy(supplied.read_text())
    settings=NomadExperimentSettings('IPTS-1','h','c',instrument_profile_dataset_id='original',
        selected_banks=(5,),profile_bank=1,profile_acknowledged=True)
    first=NomadWatchController(service,settings);first._read_scan_metadata=lambda run:{}
    run=first.discover()[0];first.submit(run)
    first.state.mark_completed(run.run_id,['final-gpx'],galaxy_job_id='job');first.persist_state()
    def unavailable(identifier):raise OSError('Saved profile temporarily unavailable')
    service.load_text_document=unavailable
    restored=NomadWatchController(service,settings);restored._read_scan_metadata=lambda run:{}
    assert restored.restore_latest_state() and len(restored.state.completed)==1
    with pytest.raises(ValueError,match='temporarily unavailable'):
        mapped_calibration({'run_id':run.run_id,'bank':5,'instrument':'NOM'},restored,{})
    assert len(service.snapshots)==1


@pytest.mark.parametrize('which',['data','sidecar'])
def test_replaced_reductions_are_flagged_below_backfill_floor(source,supplied,monkeypatch,which):
    monkeypatch.setattr(WatchDefinition,'source_directory',property(lambda self:str(source.parent)))
    service=Galaxy(supplied.read_text())
    settings=NomadExperimentSettings('IPTS-1','h','c',instrument_profile_dataset_id='original',
        selected_banks=(5,),profile_bank=1,profile_acknowledged=True,initial_backfill_limit=5)
    c=NomadWatchController(service,settings);c._read_scan_metadata=lambda run:{}
    old=c.discover()[0]
    c.state.discovered[old.run_id]=replace(old,scientific_summary={'scientific_status':'ok'})
    target=source if which=='data' else source.with_suffix('.json')
    target.write_text(target.read_text()+'\n')
    assert not c.discover()  # Never creates a second job automatically.
    flagged=c.state.discovered[old.run_id]
    assert flagged.scientific_summary['scientific_status']=='needs_review'
    assert flagged.scan_metadata['source_revision_warning']
    with pytest.raises(ValueError,match='changed after discovery'):c._prepare_run(flagged)
    count=len(service.records);c.discover();assert len(service.records)==count
    restored=NomadWatchController(service,settings);restored._read_scan_metadata=lambda run:{}
    assert restored.restore_latest_state()
    restored.discover();assert len(service.records)==count


def test_staged_bank_carries_durable_review_notice(source,supplied,tmp_path):
    # The actual staged file, rather than a separate UI object, crosses into
    # Analyze so that a closed NOVA session cannot lose these notices.
    setup=nomad.inspect_reduced_setup(source)
    data,_,_=nomad.stage_bank(source,setup,5,supplied,1,tmp_path/'stage',acknowledged=True)
    marker=next(line for line in data.read_text().splitlines() if line.startswith('# RADAR-PD input provenance: '))
    receipt=json.loads(marker.split(': ',1)[1])
    assert receipt['source_bank']==5 and receipt['profile_bank']==1
    assert receipt['warnings'][0]['code']=='unverified_nomad_profile'
    assert receipt['source_sha256']==setup.source_sha256


def test_lost_ack_recovery_uses_immutable_input_identity(source,supplied,monkeypatch):
    monkeypatch.setattr(WatchDefinition,'source_directory',property(lambda self:str(source.parent)))
    service=Galaxy(supplied.read_text())
    settings=NomadExperimentSettings('IPTS-1','h','c',instrument_profile_dataset_id='original',
        selected_banks=(5,),profile_bank=1,profile_acknowledged=True)
    first=NomadWatchController(service,settings);first._read_scan_metadata=lambda run:{}
    run=first.discover()[0]
    record=first.launch_submission(run)  # Galaxy accepted it; no local acknowledgement checkpoint.
    restored=NomadWatchController(service,settings);restored._read_scan_metadata=lambda run:{}
    assert restored.restore_latest_state()
    assert restored.reconcile_recent_runs()==1
    assert restored.state.submitted[run.run_id].galaxy_job_id==record.galaxy_job_id
    side=source.with_suffix('.json');side.write_text(side.read_text()+'\n')
    revised=NomadWatchController(service,settings);revised._read_scan_metadata=lambda run:{}
    new_run=revised.discover()[0]
    assert revised._run_name(new_run)!=record.name
    assert revised.reconcile_recent_runs()==0
    assert new_run.run_id in revised.state.discovered
