"""Bounded structural/numeric inspection of explicit neutron SLOG/FXYE banks.

This checks file completeness and export geometry, not calibration validity.
Instrument adapters remain responsible for run naming and reduction evidence.
"""
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import re


@dataclass(frozen=True)
class TofBank:
    bank: int
    channels: int
    records: int
    header: str
    difc: float
    angle: float
    minimum_tof: float
    maximum_tof: float
    numeric_sha256: str
    geometry_header: str
    quality_errors: tuple[str, ...] = ()
    quality_details: tuple[str, ...] = ()


def signature(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def inspect_slog_banks(path, run_number, *, label, selected_bank=None, inventory_only=False, allowed_run_numbers=None):
    path = Path(path)
    before = signature(path)
    if before[0] > 64 * 1024 * 1024:
        raise ValueError(f'{label} reduction exceeds the 64 MiB inspection limit')
    banks, prefix, values, digest = [], [], None, sha256()
    geometry, declared, count, errors = None, None, 0, []
    invalid_count, first_invalid = 0, None
    invalid_fields={'coordinates':0,'intensity':0,'uncertainty':0}
    malformed_count,first_malformed=0,None
    number = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'

    def finish():
        if values is None:
            return
        if count != values['records']:
            raise ValueError(f"{label} physical bank {values['bank']} is truncated or still being written: found {count} of {values['records']} records. Wait for completion or obtain a corrected reduction.")
        details = []
        if invalid_count:
            fields=', '.join(f'{name}={count}' for name,count in invalid_fields.items())
            details.append(f"Run {run_number}, physical bank {values['bank']}: {invalid_count} invalid numeric record(s) ({fields}); first is record {first_invalid[0]} ({', '.join(first_invalid[4])}; TOF={first_invalid[1]:g}, intensity={first_invalid[2]:g}, uncertainty={first_invalid[3]:g}). Check the reduction; no records are deleted automatically.")
        if malformed_count:
            details.append(f"Run {run_number}, physical bank {values['bank']}: {malformed_count} malformed FXYE record(s); numeric field failures could not be classified (first is record {first_malformed}). Check the reduction; no records are deleted automatically.")
        if errors and not inventory_only and (selected_bank is None or values['bank'] == selected_bank):
            raise ValueError(errors[0] + ('. '+' '.join(details) if details else f". Check physical bank {values['bank']} in the reduced file."))
        banks.append(TofBank(**values, numeric_sha256=bank_digest.hexdigest(),
                             quality_errors=tuple(dict.fromkeys(errors)), quality_details=tuple(details)))

    with path.open('rb') as stream:
        for line in stream:
            digest.update(line)
            if len(line) > 8192:
                raise ValueError(f'{label} GSAS line exceeds the supported size')
            text = line.decode('utf-8').strip()
            if text.startswith('# Total flight path'):
                found = re.search(r'tth\s+(' + number + r')deg,\s*DIFC\s+(' + number + ')', text)
                if not found:
                    raise ValueError(f'{label} bank export geometry is incomplete')
                geometry = float(found[1]), float(found[2]), text
            if text.startswith('BANK'):
                finish()
                match = re.fullmatch(r'BANK\s+(\d+)\s+(\d+)\s+(\d+)\s+SLOG\s+.*\s+FXYE', text)
                if not match or not geometry:
                    raise ValueError(f'{label} requires explicit SLOG/FXYE banks with export geometry')
                bank, channels, records = map(int, match.groups())
                if bank not in range(1, 7) or records <= 0 or channels != records:
                    raise ValueError(f'Invalid {label} physical bank or record counts')
                if not all(math.isfinite(v) and v > 0 for v in geometry[:2]) or geometry[0] >= 180:
                    raise ValueError(f'Invalid {label} export geometry')
                values = dict(bank=bank, channels=channels, records=records, header=text,
                              angle=geometry[0], difc=geometry[1], geometry_header=geometry[2],
                              minimum_tof=0., maximum_tof=0.)
                geometry, count, bank_digest, errors = None, 0, sha256(), []
                invalid_count, first_invalid = 0, None
                invalid_fields={'coordinates':0,'intensity':0,'uncertainty':0}
                malformed_count,first_malformed=0,None
                continue
            if values is None:
                prefix.append(text)
                match = re.fullmatch(r'#\s*(\d+)\s+Histograms', text)
                if match:
                    declared = int(match[1])
                if len(prefix) > 100:
                    raise ValueError(f'No {label} bank in the bounded GSAS header')
            elif text and not text.startswith('#'):
                parts = text.split()
                try:
                    if len(parts) != 3:
                        raise ValueError()
                    x, y, sigma = map(float, parts)
                except ValueError:
                    errors.append(f'Malformed {label} FXYE record')
                    malformed_count+=1
                    if first_malformed is None:first_malformed=count+1
                    count += 1
                    bank_digest.update(line)
                    continue
                bad_fields=[]
                if not math.isfinite(x) or x<=0 or (count and x<=values['maximum_tof']):
                    bad_fields.append('coordinates')
                    invalid_fields['coordinates']+=1
                if not math.isfinite(y):
                    bad_fields.append('intensity')
                    invalid_fields['intensity']+=1
                if not math.isfinite(sigma) or sigma<=0:
                    bad_fields.append('uncertainty')
                    invalid_fields['uncertainty']+=1
                numeric_invalid=(not all(math.isfinite(v) for v in (x,y,sigma)) or sigma<=0 or x<=0)
                if numeric_invalid:
                    errors.append(f'Nonfinite data or nonpositive uncertainty/TOF in {label} bank')
                nonincreasing=bool(count and x<=values['maximum_tof'])
                if nonincreasing:
                    errors.append(f'{label} bank TOF must increase strictly')
                if bad_fields:
                    invalid_count += 1
                    if first_invalid is None:first_invalid=(count+1,x,y,sigma,tuple(bad_fields))
                if math.isfinite(x) and x > 0:
                    if not values['minimum_tof']:
                        values['minimum_tof'] = x
                    values['maximum_tof'] = x
                count += 1
                bank_digest.update(line)
    finish()
    run = re.search(r'Sample Run:\s*(\d+)', '\n'.join(prefix))
    if not run or int(run[1]) not in (allowed_run_numbers or (run_number,)):
        raise ValueError(f'{label} filename and Sample Run header disagree')
    if not banks or declared != len(banks) or len({b.bank for b in banks}) != len(banks):
        raise ValueError(f'Missing, duplicate or incomplete {label} diffraction banks')
    if signature(path) != before:
        raise ValueError(f'{label} reduction changed during inspection; wait for completion')
    return tuple(banks), before, digest.hexdigest(), prefix
