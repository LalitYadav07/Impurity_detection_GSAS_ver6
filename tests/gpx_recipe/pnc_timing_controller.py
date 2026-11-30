"""One bounded, sequential matched PNC timing job; held until plan release."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tempfile
import time

from pnc_timing_driver import (Deadline, expected, roster, retention, run_case,
                               prepare_fixture, write_json, WORKLOAD_ORDER)
from pnc_timing_isolation import (file_record, isolated_renderer, load_records,
                                  native_factory, verify_tree)

RAW_COMMIT='de43d9cba4d3c9ee814e9773ba25af44e8d52962'
RAW_PROOF_SHA='630d90ea44fce47f1a524693abbdc2523af0e05df5a37056f5dc0d7a2b23c376'
LIMITS=dict(CPU=1,GPU=0,memory_bytes=8*1024**3,body_seconds=240,outer_seconds=270,
            profiles=512,SF=896,output_bytes=32*1024**2,output_files=512)


def read_json(path, maximum=512*1024):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or not 0<path.stat().st_size<=maximum:
        raise ValueError('Bounded ordinary JSON input required')
    return json.loads(path.read_text())


def validate_plan(plan, *, execute=False):
    if plan.get('schema')!='radar-PNC-timing-execution/v1' or plan.get('limits')!=LIMITS:
        raise ValueError('Exact timing schema/resource limits required')
    if type(plan.get('execution_authorized'))is not bool or execute and not plan['execution_authorized']:
        raise ValueError('Timing execution has not been released')
    if plan.get('raw_commit')!=RAW_COMMIT or plan.get('raw_proof_sha256')!=RAW_PROOF_SHA:
        raise ValueError('Qualified raw source/proof binding differs')
    if plan.get('cases')!=roster():raise ValueError('Fixed45-case roster changed')
    digest=plan.get('source_manifest_sha256')
    if type(digest)is not str or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Exact source manifest hash required')
    if sum(r['expected']['total_profiles'] for r in plan['cases'])!=500:
        raise ValueError('Expected native profile budget changed')
    return plan


def verify_raw_proof(path):
    if file_record(path)['sha256']!=RAW_PROOF_SHA:
        raise ValueError('Raw qualification proof changed')
    proof=read_json(path)
    if (proof.get('source')!=RAW_COMMIT or proof.get('run_id')!=46411776709
            or proof.get('test_count')!=1 or proof.get('skips')!=0
            or proof.get('all_declared_file_hashes_verified')is not True
            or len(proof.get('parity',[]))!=5
            or not all(p.get('bitwise_equal')is True for p in proof['parity'])
            or len(proof.get('SF_pairs',[]))!=3
            or not all(p.get('parameters_G_hkl_d_F2_bitwise_equal')is True for p in proof['SF_pairs'])):
        raise ValueError('Raw native qualification is incomplete')
    counts=proof['counts']
    if counts['entered']!=counts['returned'] or counts['entered']!={
            'batch':0,'profile':29,'raw_sum':7,'scalar_peak':2234,'structure_factor':32}:
        raise ValueError('Raw native call proof differs')
    return dict(run_id=proof['run_id'],source=proof['source'],sha256=RAW_PROOF_SHA)


def source_preflight(plan, test_root, package_root):
    root=Path(test_root).resolve()
    manifest=root/'controls/pnc-timing-source-manifest.json'
    if file_record(manifest)['sha256']!=plan['source_manifest_sha256']:
        raise ValueError('Timing source manifest differs')
    data=read_json(manifest)
    package_root=Path(package_root).resolve()
    for name,record in data['files'].items():
        if '..' in Path(name).parts:raise ValueError('Source path escaped its declared root')
        if name.startswith('nova/src/gpx_recipe/'):
            path=package_root/name.removeprefix('nova/src/gpx_recipe/')
        elif name.startswith('tests/gpx_recipe/'):
            path=root/name.removeprefix('tests/gpx_recipe/')
        else:raise ValueError('Unknown source root')
        if file_record(path)!=record:raise ValueError('Timing source changed: '+name)
    isolation=read_json(root/'controls/pnc-timing-source-isolation.json')
    verify_tree(package_root,isolation['current_files'])
    if len(isolation['shared_files'])!=458:
        raise ValueError('Historical shared dependency closure differs')
    for name,value in isolation['shared_files'].items():
        if isolation['current_files'][name]!=value:raise ValueError('Historical dependency differs')
    proof=verify_raw_proof(root/'controls/pnc-timing-raw-proof.json')
    return dict(files=len(data['files']),shared_dependencies=458,raw_qualification=proof,
                source_manifest_sha256=plan['source_manifest_sha256'])


def runtime_preflight(plan, test_root, output):
    import gpx_recipe
    from pnc_native_preflight import main as native_preflight
    from gpx_recipe.preparation import structural_examples as examples
    from gpx_recipe.structural_live.optimization import native_pnc_forward as raw
    root=Path(gpx_recipe.__file__).resolve().parent
    if root!=Path('/opt/radar-symmetry/gpx_recipe'):
        raise ValueError('Exact installed image package root required')
    proof=source_preflight(plan,test_root,root)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    native_preflight(Path(test_root)/'controls/pnc-timing-source-manifest.json',test_root,output/'NATIVE-PREFLIGHT.json')
    # Exact aliases can be imported and the renderer cloned without a state,
    # profile or SF calculation. Both implementations retain original natives.
    original=raw.for_source;records=load_records(Path(test_root)/'controls/pnc_records_7c27.py')
    for factory in (native_factory,records.for_source,raw.for_source):isolated_renderer(examples,factory)
    if raw.for_source is not original:raise ValueError('Installed raw factory was changed')
    affinity=sorted(os.sched_getaffinity(0))
    if not affinity:raise ValueError('An actual CPU affinity is required')
    os.sched_setaffinity(0,{affinity[0]})
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        if os.environ.get(name)!='1':raise ValueError('One-thread numerical runtime required')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('GPU visibility must be empty')
    memory=int(Path('/sys/fs/cgroup/memory.max').read_text().strip())
    quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().strip().split()
    if memory!=8*1024**3 or quota=='max' or int(quota)!=int(period):
        raise ValueError('Exact hard8GiB/oneCPU container limits required')
    proof.update(python=sys.version,affinity=sorted(os.sched_getaffinity(0)),
                 original_affinity=affinity,memory_limit_bytes=memory,cpu_quota=quota,cpu_period=period,
                 native_profile_calls=0,native_SF_calls=0)
    write_json(output/'PREFLIGHT.json',proof)
    return proof


def child(plan_path, output, repeat, variant, seconds):
    plan=validate_plan(read_json(plan_path),execute=True)
    if type(repeat)is not int or not 1<=repeat<=5 or variant not in ('native','records','raw'):
        raise ValueError('Exact child repeat and variant required')
    test_root=Path(__file__).resolve().parent
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    proof=runtime_preflight(plan,test_root,output)
    from gpx_recipe.preparation import structural_examples as examples
    from gpx_recipe.structural_live.optimization import native_pnc_forward as raw
    records=load_records(test_root/'controls/pnc_records_7c27.py')
    factory={'native':native_factory,'records':records.for_source,'raw':raw.for_source}[variant]
    deadline=Deadline(seconds);results=[]
    status=dict(schema='radar-PNC-timing-child/v1',state='incomplete',repeat=repeat,variant=variant,
                preflight=proof,cases=results)
    began=time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix='pnc-timing-child-',dir='/tmp') as scratch:
            for workload in WORKLOAD_ORDER[repeat-1]:
                spec=expected(variant,workload)
                result=run_case(output/workload,variant,workload,fixture=prepare_fixture,
                    examples=examples,factory=factory,deadline=deadline,
                    profile_allocation=spec['profiles'],scratch_parent=scratch)
                results.append(result);write_json(output/'CHILD.json',status)
        status['state']='passed'
    except BaseException as error:
        status['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        status['seconds']=time.perf_counter()-began
        status['completed_profiles']=sum(c['native_completed']+c['setup_calls']['returned']['profile'] for c in results)
        write_json(output/'CHILD.json',status);retention(output)


def terminate_owned(process):
    if process.poll()is None:
        os.killpg(process.pid,signal.SIGTERM)
        try:process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=2)


def log_receipt(source, target, limit=128*1024):
    digest=hashlib.sha256();size=0
    with Path(source).open('rb') as incoming,Path(target).open('xb') as kept:
        while block:=incoming.read(64*1024):
            digest.update(block)
            if size<limit:kept.write(block[:limit-size])
            size+=len(block)
        kept.flush();os.fsync(kept.fileno())
    return dict(bytes=size,sha256=digest.hexdigest(),retained_bytes=min(size,limit),
                truncated_console_only=size>limit)


def saved_summary(output):
    from pnc_timing_driver import compare_saved
    comparisons=[];timing={};output=Path(output)
    for repeat in range(1,6):
        for workload in WORKLOAD_ORDER[repeat-1]:
            base=output/f'r{repeat}-native'/workload/'RETURN.npz'
            for variant in ('records','raw'):
                other=output/f'r{repeat}-{variant}'/workload/'RETURN.npz'
                comparisons.append(dict(repeat=repeat,variant=variant,workload=workload,
                    arrays=compare_saved(base,other)))
    if not all(x['equal'] for c in comparisons for x in c['arrays'].values()):
        write_json(output/'PARITY.json',comparisons)
        raise ValueError('Saved matched native parity differs')
    for variant in ('native','records','raw'):
        for workload in ('repeated32','paired8','unique8'):
            rows=[read_json(output/f'r{r}-{variant}'/workload/'CASE.json') for r in range(1,6)]
            fields=('preparation_seconds','renderer_inclusive_seconds','persistence_seconds',
                'renderer_compute_estimate_seconds','app_compute_estimate_seconds',
                'preparation_plus_renderer_seconds','forward_cpu_seconds')
            values={key:[r[key] for r in rows] for key in fields}
            values['forward_seconds']=[r['timing_seconds']['forward_curves'] for r in rows]
            timing[f'{variant}/{workload}']={key:dict(values=v,median=statistics.median(v),
                IQR=statistics.quantiles(v,n=4,method='inclusive')[2]-statistics.quantiles(v,n=4,method='inclusive')[0])
                for key,v in values.items()}
    result=dict(comparisons=comparisons,timing=timing,
        scope='5 paired repeats, one invented PNC fixture; app estimate subtracts only measured diagnostic persistence. Instrumented full totals retained. No broad speed qualification.')
    write_json(output/'PARITY.json',comparisons);write_json(output/'SUMMARY.json',result)
    return result


def run(plan_path, output):
    plan=validate_plan(read_json(plan_path),execute=True)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    runtime_preflight(plan,Path(__file__).resolve().parent,output)
    started=time.monotonic();deadline=started+240;reserved=0;children=[]
    status=dict(schema='radar-PNC-timing-job/v1',state='incomplete',children=children,
                plan=file_record(plan_path),limits=LIMITS,body_seconds=0.)
    try:
        for repeat in range(1,6):
            order=[]
            for row in roster():
                if row['repeat']==repeat and row['variant'] not in order:order.append(row['variant'])
            for variant in order:
                rows=[r for r in roster() if r['repeat']==repeat and r['variant']==variant]
                allocation=sum(r['expected']['total_profiles'] for r in rows)
                if reserved+allocation>512:raise RuntimeError('Global native-profile allocation exceeded')
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('Global240s timing budget expired')
                reserved+=allocation
                item=dict(repeat=repeat,variant=variant,reserved_profiles=allocation,state='starting')
                children.append(item);status['reserved_profiles']=reserved;write_json(output/'RESULT.json',status)
                child_output=output/f'r{repeat}-{variant}'
                with tempfile.TemporaryDirectory(prefix='pnc-timing-log-',dir='/tmp') as temporary:
                    log=Path(temporary)/'console.log'
                    with log.open('wb') as stream:
                        process=subprocess.Popen([sys.executable,__file__,'--child',str(plan_path),
                            str(child_output),str(repeat),variant,str(remaining)],stdout=stream,stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL,start_new_session=True)
                        item.update(pid=process.pid,state='running');write_json(output/'RESULT.json',status)
                        failure=None
                        try:
                            while process.poll()is None:
                                if time.monotonic()>=deadline:raise TimeoutError('Global240s timing budget expired')
                                if log.stat().st_size>16*1024**2:raise RuntimeError('Child console exceeded bounded scratch')
                                retention(output);time.sleep(.1)
                        except BaseException as error:
                            failure=error
                        finally:terminate_owned(process)
                    item['exit_code']=process.returncode
                    item['console']=log_receipt(log,output/f'r{repeat}-{variant}.log')
                if failure is not None:raise failure
                if type(process.returncode)is not int or process.returncode!=0:
                    raise RuntimeError('Timing child failed; no retry: '+str(process.returncode))
                receipt=read_json(child_output/'CHILD.json')
                if receipt['state']!='passed' or receipt['completed_profiles']!=allocation:
                    raise ValueError('Child native-profile receipt differs')
                item.update(state='passed',completed_profiles=receipt['completed_profiles'])
                write_json(output/'RESULT.json',status)
        saved_summary(output);status['state']='passed';status['scientific_calls_expected']=dict(profile=500,SF_derived=850,records_batches=200,raw_sums=200)
    except BaseException as error:
        status['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        status['body_seconds']=time.monotonic()-started
        write_json(output/'RESULT.json',status);retention(output)


def main(args):
    if len(args)==3 and args[0]=='--preflight':
        plan=validate_plan(read_json(args[1]));return runtime_preflight(plan,Path(__file__).resolve().parent,args[2])
    if len(args)==3 and args[0]=='--run':return run(args[1],args[2])
    if len(args)==6 and args[0]=='--child':
        return child(args[1],args[2],int(args[3]),args[4],float(args[5]))
    raise SystemExit('Use --preflight PLAN OUTPUT, --run PLAN OUTPUT, or private --child')


if __name__=='__main__':main(sys.argv[1:])
