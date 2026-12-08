"""Normalized NOMAD Bragg products with explicit, reviewed profile mappings."""
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from .nomad_products import Product,product_from_path,slice_metadata_path,slice_window,member_runs,SLICED_FOLDER,SUMMED_FOLDER
from .tof_fxye import TofBank as NomadBank, inspect_slog_banks
from .nomad_corrections import declared_corrections

VERSION = 'nomad-normalized-bragg-products/v2'
LEGACY_VERSION = 'nomad-individual-bragg/v1'
MODERN_FOLDER = 'shared/autoreduce/multi_banks/GSAS'
LEGACY_FOLDER = 'shared/autoreduce'
_FILE = re.compile(r'(?:NOM_(\d+)|NOM(\d+)tof)\.gsa', re.I)
_IDL_FOLDER = re.compile(r'shared/(?:autoNOM|autoMTS|manuNOM)[A-Za-z0-9_-]*/GSAS', re.I)
_MAX_GSA = 64 * 1024 * 1024


def signature(path):
    stat = Path(path).stat()
    return (stat.st_size, stat.st_mtime_ns)


def is_source_subfolder(subfolder):
    return subfolder in {MODERN_FOLDER, LEGACY_FOLDER,SLICED_FOLDER,SUMMED_FOLDER} or bool(_IDL_FOLDER.fullmatch(str(subfolder)))


def run_number_from_filename(name):
    product=product_from_path(name)
    return product.run_number if product else None


def source_directory(ipts, subfolder=MODERN_FOLDER):
    if not re.fullmatch(r'IPTS-\d+', str(ipts).upper()) or not is_source_subfolder(subfolder):
        raise ValueError('Choose an IPTS and a supported normalized NOMAD Bragg product folder')
    return Path('/SNS/NOM') / str(ipts).upper() / subfolder


def reduction_input_path(path):
    path = Path(path)
    return path.parent.parent / 'Input' / (path.stem+'.json') if path.parent.name == 'GSAS' else path.with_suffix('.json')


def directory_listing(directory):
    import os
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f'NOMAD Bragg product directory is unavailable: {root}')
    rows = []
    with os.scandir(root) as entries:
        for e in entries:
            if not e.name.lower().endswith('.gsa') or not e.is_file(follow_symlinks=False):
                continue
            try:
                stat = e.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            product=product_from_path(root/e.name)
            if product is None:continue
            row={'path':str(root/e.name), 'size':stat.st_size, 'modified_ns':stat.st_mtime_ns}
            if product.kind=='slice':
                try:
                    window=slice_window(slice_metadata_path(root/e.name))
                    if window['run_number']!=product.run_number:raise ValueError('Processed slice parent differs from its filename')
                    row['product_order']=window['start']
                except (OSError,ValueError,KeyError,ImportError) as exc:row['product_metadata_error']=str(exc)
            rows.append(row)
    return rows


def source_options(ipts):
    options = [{'title': title, 'value': folder} for title, folder in
            [('Individual Bragg reductions',MODERN_FOLDER), ('Legacy individual reductions',LEGACY_FOLDER),
             ('Temperature-sliced normalized Bragg reductions',SLICED_FOLDER),
             ('Summed setpoint normalized Bragg reductions',SUMMED_FOLDER)]
            if source_directory(ipts,folder).is_dir()]
    # Each named family remains an explicit, separate watch. Never recursively
    # merge regenerated products, unnormalized data, PDF or summed exports.
    shared = source_directory(ipts, LEGACY_FOLDER).parent
    if shared.is_dir():
        families = sorted(p.name for p in shared.iterdir()
                          if not p.is_symlink() and p.is_dir()
                          and is_source_subfolder(f'shared/{p.name}/GSAS'))
        options += [{'title':f'IDL reductions · {name}','value':f'shared/{name}/GSAS'}
                    for name in families[:25] if (shared/name/'GSAS').is_dir()]
    return options


@dataclass(frozen=True)
class NomadSetup:
    run_number: int
    banks: tuple[NomadBank, ...]
    source_signature: tuple[int,int]
    source_sha256: str
    sidecar_path: str
    sidecar_signature: tuple[int,int] | None
    sidecar_sha256: str
    calibration: str
    environment: str
    title: str
    warnings: tuple[str,...]
    source_family: str = 'NOMAD individual GSAS/SLOG'
    product_kind: str = 'individual'
    product_id: str | None = None
    member_runs: tuple[int,...] = ()
    product_metadata: dict | None = None
    declared_corrections: dict = field(default_factory=dict)
    material_comparison: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


def inspect_reduced_setup(path, *, selected_bank=None, inventory_only=False):
    path = Path(path)
    if selected_bank is not None and (isinstance(selected_bank,bool) or selected_bank not in range(1,7)):
        raise ValueError('Choose a supported NOMAD histogram label')
    product=product_from_path(path)
    run_number=product.run_number if product else None
    before = signature(path)
    if run_number is None or before[0] > _MAX_GSA:
        raise ValueError('Expected a supported normalized NOMAD individual, sliced or explicitly summed Bragg product')
    banks,before,source_hash,prefix=inspect_slog_banks(path,run_number,label='NOMAD',
        selected_bank=selected_bank,inventory_only=inventory_only,
        allowed_run_numbers=product.members or (run_number,))
    sidecar=reduction_input_path(path);side_sig=None;side_hash='';calibration='';environment='';notices=[];corrections={}
    if sidecar.is_file():
        side_sig=signature(sidecar)
        if side_sig[0]>1048576:raise ValueError('NOMAD reduction input exceeds the metadata limit')
        raw=sidecar.read_bytes();side_hash=sha256(raw).hexdigest();config=json.loads(raw)
        if not isinstance(config,dict) or not isinstance(config.get('Sample'),dict):
            raise ValueError('Invalid NOMAD reduction input')
        sample=config['Sample']
        corrections=declared_corrections(config)
        expected=product.members or (run_number,)
        declared_runs = str(sample.get('Runs','')).strip()
        actual = ((int(declared_runs),) if product.kind != 'sum' and re.fullmatch(r'\d+', declared_runs)
                  else member_runs(declared_runs))
        if actual!=expected:
            raise ValueError('Reduction input is summed or differs from this exact NOMAD product membership')
        if str(config.get('Instrument','NOMAD')).upper() not in {'NOM','NOMAD'}:
            raise ValueError('Reduction input names another instrument')
        calibration_config = config.get('Calibration') or {}
        if not isinstance(calibration_config, dict):
            raise ValueError('Invalid NOMAD detector calibration metadata')
        calibration=str(calibration_config.get('Filename') or '')
        environment=json.dumps(config.get('Environment') or {},sort_keys=True)
        if not isinstance(config.get('Environment'),dict) or not config['Environment'].get('Name'):
            notices.append('Sample environment is not recorded; verify profile compatibility before interpretation')
        if sample.get('DummyInfo') is not False:
            notices.append('Reduction uses placeholder or unconfirmed sample corrections; fractions are exploratory')
        if sample.get('PushPositiveLevel'):
            notices.append('Reduction records an intensity positivity shift; quantitative intensity interpretation needs review')
        if signature(sidecar)!=side_sig:raise ValueError('NOMAD reduction input changed during inspection')
    else:
        notices.append('Original reduction input is unavailable; corrections and calibration provenance are unconfirmed')
    if not calibration:notices.append('Applied detector calibration is not recorded')
    title=next((v[2:] for v in prefix if v.startswith('# ')),'')
    family = 'NOMAD IDL individual GSAS/SLOG' if any('File generated by IDL' in v for v in prefix) else 'NOMAD individual GSAS/SLOG'
    product_metadata=None
    if product.kind=='slice':
        window=slice_window(slice_metadata_path(path))
        if window['run_number']!=run_number:raise ValueError('Processed slice parent differs from its GSAS product')
        product_metadata=window
        family='NOMAD normalized Mantid temperature-sliced GSAS/SLOG'
    elif product.kind=='sum':family='NOMAD normalized explicitly summed GSAS/SLOG'
    return NomadSetup(run_number,tuple(banks),before,source_hash,str(sidecar),side_sig,side_hash,
                      calibration,environment,title,tuple(notices),family,product.kind,product.product_id,product.members,product_metadata,
                      corrections)


def _profile_blocks(text):
    chunks=re.split(r'(?mi)^(?=#\s*Bank\s+\d+)',text)
    blocks={}
    for chunk in chunks:
        fields={}
        for line in chunk.splitlines():
            if line.lstrip().startswith('#'):continue
            for pair in line.split(';'):
                if ':' not in pair:continue
                key,value=pair.split(':',1);key=key.strip()
                if key in fields:raise ValueError(f'Duplicate parameter {key!r} in a GSAS-II profile block; remove the ambiguity or choose a corrected profile')
                fields[key]=value.strip()
        if not fields:continue
        required={'Type','Bank','difC','2-theta','alpha','beta-0','beta-1','sig-0','sig-1','sig-2'}
        missing=sorted(required-fields.keys())
        if missing:
            raise ValueError('Profile must contain complete neutron TOF peak-shape parameters; missing: '+', '.join(missing)+'. Choose a complete PNT .instprm file.')
        if fields.get('Type')!='PNT':
            raise ValueError(f"Profile must contain complete neutron TOF peak-shape parameters; Type is {fields.get('Type')!r}, expected PNT. Choose a neutron TOF profile.")
        numeric={}
        for key,value in fields.items():
            if key=='Type':continue
            try:numeric[key]=float(value)
            except ValueError:raise ValueError(f'Profile parameter {key!r} is not numeric: {value[:80]!r}. Correct or replace the instrument profile.') from None
            if not math.isfinite(numeric[key]):
                raise ValueError(f'Profile parameter {key!r} is nonfinite. Correct or replace the instrument profile.')
        bank=int(numeric['Bank'])
        if bank<1 or bank!=numeric['Bank'] or bank in blocks:
            raise ValueError('Duplicate or invalid instrument Bank labels; ambiguous profiles cannot be selected')
        blocks[bank]=(chunk,numeric)
    if not blocks:raise ValueError('No usable GSAS-II profile bank')
    return blocks


@dataclass(frozen=True)
class ProfileSnapshot:
    path: str
    signature: tuple[int, int]
    sha256: str
    blocks: tuple


def read_profile_snapshot(path):
    """Parse one bounded, byte-identified profile for this invocation only."""
    path=Path(path)
    if path.suffix.lower()!='.instprm':
        raise ValueError('Peak-profile inspection requires a bounded GSAS-II .instprm file')
    before=signature(path)
    if before[0]>1048576:
        raise ValueError('Peak-profile inspection requires a bounded GSAS-II .instprm file')
    with path.open('rb') as stream:raw=stream.read(1048577)
    if len(raw)>1048576:
        raise ValueError('Peak-profile inspection requires a bounded GSAS-II .instprm file')
    if signature(path)!=before or len(raw)!=before[0]:
        raise ValueError('NOMAD profile changed during inspection; check again')
    text=raw.decode('utf-8-sig').replace('\r\n','\n').replace('\r','\n')
    blocks=_profile_blocks(text)
    frozen=tuple((bank,chunk,tuple(coeff.items())) for bank,(chunk,coeff) in blocks.items())
    return ProfileSnapshot(str(path.absolute()),before,sha256(raw).hexdigest(),frozen)


def require_profile_unchanged(snapshot):
    path=Path(snapshot.path)
    before=signature(path)
    if before!=snapshot.signature:
        raise ValueError('NOMAD profile changed during the experiment check; check again')
    with path.open('rb') as stream:raw=stream.read(1048577)
    if len(raw)>1048576 or signature(path)!=before or sha256(raw).hexdigest()!=snapshot.sha256:
        raise ValueError('NOMAD profile changed during the experiment check; check again')


def profile_blocks(path):
    snapshot=read_profile_snapshot(path)
    return {bank:(chunk,dict(coeff)) for bank,chunk,coeff in snapshot.blocks}


def validate_profile(setup, bank, path, profile_bank, *, acknowledged=False, allow_invalid_counts=False,
                     _profile_loader=None):
    if not acknowledged:
        raise ValueError('Confirm the supplied profile and its physical-bank mapping; automatic NOMAD profiles are not yet validated')
    selected=next((b for b in setup.banks if b.bank==bank),None)
    if not selected:raise ValueError(f'Selected physical bank {bank} is absent from run {setup.run_number}; available physical banks: '+', '.join(str(b.bank) for b in setup.banks)+'. Select an available bank.')
    if selected.quality_errors and not (allow_invalid_counts and all(error=='Nonfinite data or nonpositive uncertainty/TOF in NOMAD bank' for error in selected.quality_errors)):
        detail=' '.join(selected.quality_details)
        raise ValueError(f'Selected NOMAD physical bank {bank} has invalid numerical records. {detail} Correct the reduction or choose another usable physical bank; no records are deleted automatically.')
    snapshot=(_profile_loader or read_profile_snapshot)(path)
    if snapshot.path!=str(Path(path).absolute()):
        raise ValueError('NOMAD profile snapshot belongs to a different path')
    blocks={label:(chunk,dict(coeff)) for label,chunk,coeff in snapshot.blocks}
    if profile_bank not in blocks:raise ValueError(f'Selected profile Bank label {profile_bank} is absent from {Path(path).name}; available labels: '+', '.join(map(str,sorted(blocks)))+'. Choose the matching Bank label; ordinal block numbers are not bank labels.')
    text,coeff=blocks[profile_bank]
    # Export DIFC describes nominal geometry, not the calibrated TOF polynomial.
    # Published 2019B bank 2/3 calibrations differ by ~0.84%/2.44%; a 0.5%
    # cutoff incorrectly rejects them. This remains a wrong-bank sanity bound,
    # with explicit acknowledgement and review, never calibration acceptance.
    if not math.isfinite(selected.difc) or selected.difc<=0:
        raise ValueError(f'Run {setup.run_number}, physical bank {bank} has invalid export DIFC {selected.difc}; use a corrected reduction.')
    difference=abs(coeff['difC']/selected.difc-1)
    if coeff['difC']<=0 or difference>.05:
        raise ValueError(f"Profile DIFC is incompatible for run {setup.run_number}, physical bank {bank} → profile Bank {profile_bank}: export {selected.difc:.7g}, profile {coeff['difC']:.7g}, difference {difference*100:.3g}% (limit 5%). Check the chosen mapping and use the matching calibration; do not substitute nominal geometry.")
    if abs(coeff['2-theta']-selected.angle)>5:
        raise ValueError(f"Profile scattering angle conflicts for run {setup.run_number}, physical bank {bank} → profile Bank {profile_bank}: export {selected.angle:.5g}°, profile {coeff['2-theta']:.5g}°, difference {abs(coeff['2-theta']-selected.angle):.5g}° (limit 5°). Check the selected bank mapping.")
    return text,{'resolver':VERSION,'verification':'user_supplied_not_automatically_validated',
        'source_bank':bank,'profile_bank':profile_bank,'profile_filename':Path(path).name,
        'profile_sha256':snapshot.sha256,'calibration':setup.calibration,
        'environment':setup.environment,'export_difc':selected.difc,'profile_difc':coeff['difC'],
        'export_two_theta':selected.angle,'profile_two_theta':coeff['2-theta'],
        'two_theta_difference_degrees':abs(coeff['2-theta']-selected.angle),
        'nominal_difc_relative_difference':difference,
        'nominal_geometry_notice':('Calibrated profile DIFC differs from nominal export geometry by more than 0.5%; verify the calibration and physical-bank mapping' if difference>.005 else '')}


def stage_bank(source, setup, bank, profile_path, profile_bank, destination, *, acknowledged=False, acquisition=None, allow_invalid_counts=False):
    source=Path(source);sidecar=Path(setup.sidecar_path)
    def unchanged():
        if signature(source)!=setup.source_signature or (signature(sidecar) if sidecar.is_file() else None)!=setup.sidecar_signature:
            raise ValueError('NOMAD source or reduction input changed after inspection')
        if setup.sidecar_signature is not None and sha256(sidecar.read_bytes()).hexdigest()!=setup.sidecar_sha256:
            raise ValueError('NOMAD reduction input content changed after inspection')
        if setup.product_kind=='slice' and slice_window(slice_metadata_path(source))!=setup.product_metadata:
            raise ValueError('NOMAD processed slice metadata changed after inspection')
    unchanged()
    text,receipt=validate_profile(setup,bank,profile_path,profile_bank,acknowledged=acknowledged,allow_invalid_counts=allow_invalid_counts)
    header=[];payload=[];active=False;seen_bank=False;actual=sha256()
    selected=next(b for b in setup.banks if b.bank==bank)
    with source.open('rb') as stream:
        for raw in stream:
            actual.update(raw)
            if raw.startswith(b'BANK'):
                seen_bank=True;active=int(raw.split()[1])==bank
                if active:payload.append(re.sub(rb'^(BANK\s+)\d+',rb'\g<1>1',raw))
            elif not seen_bank:
                if raw.startswith((b'# Total flight path',b'# Data for spectrum')):continue
                header.append(re.sub(rb'^(#\s*)\d+(\s+Histograms)',rb'\g<1>1\2',raw))
            elif active and raw.strip() and not raw.lstrip().startswith(b'#'):
                payload.append(raw)
    unchanged()
    if actual.hexdigest()!=setup.source_sha256 or len(payload)!=selected.records+1:
        raise ValueError('NOMAD source changed or selected bank is incomplete')
    numeric_hash=sha256(b''.join(payload[1:])).hexdigest()
    if numeric_hash!=selected.numeric_sha256:raise ValueError('Selected bank numerical records changed')
    invalid_bins=[]
    if allow_invalid_counts:
        previous=0.
        for index,line in enumerate(payload[1:]):
            tokens=line.split();x,y,sigma=map(float,tokens)
            if not math.isfinite(x) or x<=previous:
                raise ValueError('Invalid TOF coordinates cannot be excluded by an intensity/uncertainty policy')
            previous=x
            if not math.isfinite(y) or not math.isfinite(sigma) or sigma<=0:
                invalid_bins.append(dict(record_index=index,intensity=tokens[1].decode('ascii'),uncertainty=tokens[2].decode('ascii')))
                # Importer placeholders, subsequently masked with zero weight
                # and checked against the selected fit interval by preparation.
                payload[index+1]=tokens[0]+b' 0 1\n'
    text=re.sub(r'(^|;)(\s*Bank\s*:)\s*[^;\n]+',r'\g<1>\g<2>1.0',text,flags=re.M)
    text=re.sub(r'(?mi)^#\s*Bank\s+\d+', '#Bank 1', text)
    out=Path(destination);out.mkdir(parents=True,exist_ok=True)
    data=out/f'NOM_{setup.run_number}_bank{bank}.gsa';profile=out/f'bank{bank}_profile.instprm'
    header.append(f'# Source NOMAD physical bank {bank}; staged local bank 1\n'.encode())
    header.append((selected.geometry_header+'\n').encode('ascii'))
    geometry_notices=([{'code':'nomad_profile_nominal_geometry_offset','message':receipt['nominal_geometry_notice']}] if receipt['nominal_geometry_notice'] else [])
    input_provenance={'schema':'radar-pd-input-provenance/v1','instrument':'NOM',
        'reduction_family':setup.source_family,
        'reduction_setup':{'calibration':setup.calibration,'environment':setup.environment,
                           'declared_corrections':setup.declared_corrections,
                           'material_comparison':setup.material_comparison},
        'source_bank':bank,'profile_bank':profile_bank,'calibration':setup.calibration,
        'source_sha256':setup.source_sha256,'reduction_input_sha256':setup.sidecar_sha256,
        'product_kind':setup.product_kind,'product_id':setup.product_id,'member_runs':list(setup.member_runs),
        'profile_sha256':receipt['profile_sha256'],
        'invalid_count_bin_indices':[row['record_index'] for row in invalid_bins],
        'warnings':[{'code':'unverified_nomad_profile','message':'NOMAD profile supplied by user; scientific calibration acceptance is pending'},
                    *geometry_notices,
                    *[{'code':'nomad_reduction_quality','message':message} for message in setup.warnings]]}
    if acquisition is not None:input_provenance['acquisition']=acquisition
    marker=('# RADAR-PD input provenance: '+json.dumps(input_provenance,separators=(',',':'))+'\n').encode('ascii')
    if len(marker)>8192:raise ValueError('NOMAD observation provenance exceeds its supported header size')
    header.insert(1,marker)
    data.write_bytes(b''.join(header+payload));profile.write_text(text,encoding='utf-8')
    if sha256(Path(profile_path).read_bytes()).hexdigest()!=receipt['profile_sha256']:
        raise ValueError('Supplied profile changed while staging')
    receipt.update({'source_path':str(source),'source_sha256':actual.hexdigest(),'staged_bank':1,
        'numeric_sha256':sha256(b''.join(payload[1:])).hexdigest(),'source_numeric_sha256':numeric_hash,
        'invalid_count_bins':invalid_bins,'data_sha256':sha256(data.read_bytes()).hexdigest(),
        'staged_profile_sha256':sha256(profile.read_bytes()).hexdigest(),'reduction_input_sha256':setup.sidecar_sha256,
        'warnings':list(setup.warnings),'setup':setup.as_dict()})
    (out/'bank-provenance.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return data,profile,receipt
