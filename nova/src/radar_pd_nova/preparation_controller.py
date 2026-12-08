"""Experiment-preparation interaction, with independent asynchronous ownership."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import uuid
from urllib.parse import urlsplit,urlunsplit

from gpx_recipe.preparation.reference import validate_grid
from gpx_recipe.preparation.library import MAX_ARCHIVE_BYTES as MAX_BYTES
from gpx_recipe.symmetry.compiler import file_sha
from gpx_recipe.symmetry.contracts import digest
from gpx_recipe.structural_live.defaults import DEFAULT_CELL_RADIUS
from .battery_preparation import checked_upload, capture_file
from .model_runtime import identifier
from .preparation_training_runtime import PreparationRuntime
from .preparation_discovery import PreparationDiscovery,k_vector,require_structural_coverage
from .preparation_workspace import PreparationWorkspace
from .preparation_registry import PreparationRegistry
from .preparation_limits import PREPARATION_JOBS
from .preparation_coordinates import convert_limits,native_range_label
from .uploads import inspect_cif_upload
from .checkpoint_uploads import CheckpointUploadPending

PREPARATION_PROGRESS_SECONDS = 1.0

_PREP_LOG = logging.getLogger(__name__)

# Only these actions are proven read-only with respect to preparation-job
# submission. Every other title, including future actions, remains unknown.
_PREP_READ_ONLY_ACTIONS = frozenset({
    'Reading the saved training record',
    'Finding saved preparation in this History',
})
_PREP_KNOWN_ACTION_TITLES = _PREP_READ_ONLY_ACTIONS | frozenset({
    'Inspecting the parent and bank profiles',
    'Inspecting the library’s captured parent and profiles',
    'Discovering the declared model families',
    'Capturing and starting the selected preparation',
    'Pausing new preparation work',
    'Resuming pending preparation',
    'Retrying the selected failed entry',
    'Recovering the original preparation jobs and artifacts',
    'Importing a checked portable preparation library',
    'Saving the portable library to History',
})


def finite_number(value,*,integer=False):
    if isinstance(value,bool):raise ValueError('Use a finite number')
    try:number=float(value)
    except (TypeError,ValueError):raise ValueError('Use a finite number') from None
    if not math.isfinite(number) or (integer and not number.is_integer()):raise ValueError('Use a finite whole number' if integer else 'Use a finite number')
    return int(number) if integer else number


def download_url(base,dataset):
    """Use the public Galaxy origin/prefix, never credentials in a link."""
    parsed=urlsplit(str(base))
    if (parsed.scheme not in {'http','https'} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or any(c.isspace() for c in str(base))):
        raise ValueError('Configure a public HTTP(S) Galaxy address without credentials, query or fragment')
    return urlunsplit((parsed.scheme,parsed.netloc,
        parsed.path.rstrip('/')+'/api/datasets/'+identifier(dataset)+'/display','to_ext=zip',''))


class PreparationMixin:
    def _init_preparation(self):
        self._preparation_workspace=None;self._prep_driver=None;self._prep_tasks=set();self._prep_stopping=False
        self._prep_error_diagnostics={}
        self._prep_banks={};self._prep_bank_names={};self._prep_queue_errors={};self._prep_recovering=set()
        self._prep_context=None;self._prep_catalogs=[];self._prep_discovered_identity=None
        self._prep_site_inputs={};self._prep_loaded_reference='';self._prep_return=None
        self._prep_input_revision=0
        self._prep_profile_handoff=None
        self._prep_range_axis='native'
        self._prep_structural_scope_previous=None
        self._prep_search_library=None
        self._prep_saved_records={}
        s=self.server.state
        values=dict(prep_busy=False,prep_operation='',prep_error='',prep_message='',prep_tab='new',
            prep_name='Experiment preparation',prep_parent_path='',prep_profile_path='',prep_bank_label='',
            prep_profile_bank='1',prep_grid_kind='PNT',prep_lower='3000',prep_upper='180000',prep_bins='2500',
            prep_range_coordinate='native',prep_range_message='',
            prep_bank_rows=[],prep_reference='',prep_reference_options=[],prep_context_ready=False,prep_parent_title='',
            prep_kind='magnetic',prep_k_options=[],prep_selected_k=[],prep_custom_k='',prep_site_options=[],prep_sites=[],
            prep_site_rows=[],prep_maximum_moment='6',prep_mode_radius='.05',prep_cell_radius=format(DEFAULT_CELL_RADIUS,'g'),
            prep_opd_policy='all',prep_construct_limit='100',prep_discovery_rows=[],
            prep_discovery_ready=False,prep_candidate_count=0,prep_selected_banks=[],prep_inspected_banks=[],
            prep_parallel_jobs=PREPARATION_JOBS,prep_library='',prep_library_options=[],prep_entries=[],prep_coverage='',prep_active_jobs=0,
            prep_job_status='',
            prep_library_kind='',prep_can_pause=False,prep_can_resume=False,
            prep_page=1,prep_pages=1,prep_entry_filter='all',prep_stage_filter='all',prep_stage_rows=[],
            prep_entry_search='',prep_table_count=0,
            prep_training_record_open=False,prep_training_record_title='',prep_training_record=None,
            prep_saved='',prep_saved_options=[],prep_import_path='',prep_import_source='upload',
            prep_history_archive='',prep_history_archives=[],prep_download_href='')
        self._prep_reset_values=copy.deepcopy(values)
        for key,value in values.items():setattr(s,key,value)
        s.change('prep_parent_path')(self._preparation_inputs_changed)
        s.change('prep_reference')(self._preparation_reference_changed)
        s.change('prep_kind','prep_selected_k','prep_opd_policy','prep_construct_limit')(self._preparation_scope_changed)
        s.change('prep_sites')(self._preparation_site_selection_changed)
        s.change('prep_selected_banks')(self._preparation_count_changed)
        s.change('prep_library')(self._preparation_library_changed)
        s.change('prep_page','prep_entry_filter','prep_stage_filter','prep_entry_search')(self._preparation_table_changed)
        s.change('prep_profile_path')(self._preparation_profile_changed)
        s.change('prep_range_coordinate')(self._preparation_range_coordinate_changed)

    def _preparation_root(self):
        base=Path(os.environ.get('RADAR_PD_PREPARATION_ROOT') or
            Path(getattr(self.service,'output_root',None) or tempfile.gettempdir())/'experiment-preparation')
        return base/digest([str(getattr(self.service,'history_id',None) or 'unconfigured')])[:16]

    def _preparation_store(self):
        if self._preparation_workspace is None:
            root=self._preparation_root()
            runtime=PreparationRuntime(root/'runtime',self.service,max_active_jobs=PREPARATION_JOBS)
            self._preparation_workspace=PreparationWorkspace(root,runtime)
        return self._preparation_workspace

    def _prep_schedule(self,coroutine,name):
        try:loop=asyncio.get_running_loop()
        except RuntimeError:coroutine.close();return None
        task=loop.create_task(coroutine,name=name);self._prep_tasks.add(task)
        task.add_done_callback(self._prep_tasks.discard);return task

    def _prep_action(self,coroutine,title):
        """Start one tracked action without making Trame await its lifetime."""
        s=self.server.state
        if getattr(s,'workspace_clearing',False) or getattr(s,'session_closing',False):
            coroutine.close()
            s.prep_error='Wait for the workspace reset or session shutdown to finish before starting preparation.'
            s.flush();return None
        if s.prep_busy:
            coroutine.close();return None
        try:asyncio.get_running_loop()
        except RuntimeError:coroutine.close();return None
        s=self.server.state;s.prep_busy=True;s.prep_operation=title;s.prep_error='';s.prep_message=title;s.flush()
        self._prep_schedule(self._prep_perform(coroutine,title),'radar-preparation-action')
        # Trame awaits awaitable trigger results on the serial websocket path.
        # Navigation must remain available while the tracked operation runs.
        return None

    async def _prep_perform(self,coroutine,title):
        s=self.server.state;s.prep_busy=True;s.prep_operation=title;s.prep_error='';s.prep_message=title;s.flush()
        try:await coroutine
        except ValueError as exc:s.prep_error=str(exc)
        except Exception as exc:
            reference=uuid.uuid4().hex[:10].upper()
            read_only=title in _PREP_READ_ONLY_ACTIONS
            submission_status=('not submitted by this read-only action' if read_only else 'unknown')
            operation=title if title in _PREP_KNOWN_ACTION_TITLES else 'unrecognized preparation action'
            exception_class=type(exc).__name__
            if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,79}',exception_class):exception_class='Exception'
            if isinstance(exc,TimeoutError):
                cause_guidance='The operation timed out; its outcome may be unknown.'
            elif isinstance(exc,PermissionError):
                cause_guidance='Access was denied. Check access to the required input or preparation workspace.'
            elif isinstance(exc,FileNotFoundError):
                cause_guidance='A required file was not found. Recheck the selected input, workspace, or History item.'
            else:
                cause_guidance='The operation stopped after an unexpected application error.'
            self._prep_error_diagnostics[reference]=dict(operation=operation,
                exception_type=exception_class,submission_status=submission_status)
            # Keep a small, session-local correlation index without exception
            # text, which can contain private paths, URLs or credentials.
            while len(self._prep_error_diagnostics)>32:
                self._prep_error_diagnostics.pop(next(iter(self._prep_error_diagnostics)))
            # Log only bounded identifiers and classes. Deliberately omit the
            # exception message and traceback, which may contain private data.
            _PREP_LOG.warning('preparation_action_failed reference=%s operation=%s exception_class=%s',
                reference,operation,exception_class)
            recovery=('Open Libraries and recovery to reconcile the existing queue and History before retrying.'
                if not read_only else 'If an existing preparation record is relevant, inspect it in Libraries and recovery.')
            s.prep_error=(operation+': '+cause_guidance+' ('+exception_class+'). Reference '+reference+
                '. Submission status: '+submission_status+
                '. This error handler did not retry the operation. '+recovery)
        finally:s.prep_busy=False;s.prep_operation='';s.flush()

    def open_preparation_workspace(self,**_):
        s=self.server.state
        if s.workspace_view!='preparation':self._prep_return=(s.workspace_view,s.setup_collapsed)
        s.workspace_view='preparation';s.setup_collapsed=True
        if getattr(s,'live_assistant_open',False):s.live_assistant_open=False
        self._prep_refresh();s.flush()

    def close_preparation_workspace(self,**_):
        s=self.server.state;s.workspace_view,s.setup_collapsed=self._prep_return or ('monitor',False)
        s.prep_training_record_open=False
        if hasattr(s,'sx_preparation_notice'):s.sx_preparation_notice=self._prepared_selection_caption()
        if hasattr(s,'webmon_preparation_notice'):s.webmon_preparation_notice=self._prepared_selection_caption()
        s.flush()

    def _prep_refresh(self):
        store=self._preparation_store();s=self.server.state;rows=store.registry.summaries()
        s.prep_library_options=[dict(title=f"{r['name']} · {r['prepared'] if r['prepared'] is not None else '?'} / {r['total'] or '?'} prepared",value=r['id']) for r in rows]
        references=[]
        for row in rows:
            if row['available'] and row['kinds']==['reference']:
                references.append(dict(title=row['name'],value=row['id']))
        s.prep_reference_options=references
        if not s.prep_library:
            selected=store.registry.selected_key()
            if selected in {row['id'] for row in rows}:s.prep_library=selected
        if s.prep_library:self._preparation_table_changed()
        if hasattr(s,'sx_preparation_notice') or hasattr(s,'webmon_preparation_notice'):
            caption=self._prepared_selection_caption()
            if hasattr(s,'sx_preparation_notice'):s.sx_preparation_notice=caption
            if hasattr(s,'webmon_preparation_notice'):s.webmon_preparation_notice=caption

    def _preparation_inputs_changed(self,**_):
        self._prep_input_revision+=1
        self._prep_context=None;self._prep_loaded_reference=''
        self.server.state.prep_context_ready=False;self.server.state.prep_reference=''
        self._preparation_scope_changed()

    def _preparation_reference_changed(self,**_):
        self._prep_context=None;self._prep_loaded_reference='';self._prep_site_inputs={}
        s=self.server.state;s.prep_context_ready=False;s.prep_parent_title='';s.prep_site_options=[];s.prep_sites=[]
        s.prep_k_options=[];s.prep_selected_k=[];self._preparation_scope_changed()
        if s.prep_reference:self._prep_schedule(self._prep_load_reference(s.prep_reference),'radar-preparation-parent')

    async def _prep_load_reference(self,key):
        s=self.server.state
        try:context=await asyncio.to_thread(self._preparation_store().references,key)
        except ValueError as exc:
            if s.prep_reference==key:
                try:pending=not self._preparation_store().registry.get(key).coverage()['complete']
                except ValueError:pending=False
                if pending:s.prep_message='Parent/profile inspection is queued or running. Its status is shown in Libraries.'
                else:s.prep_error=str(exc);s.prep_message=''
                s.flush()
            return
        if s.prep_reference!=key:return
        self._prep_context=context;self._prep_loaded_reference=key;parent=context['parent']
        s.prep_parent_title=parent['name']+' · '+parent['space_group']
        s.prep_site_options=[dict(title=a['label']+' ('+a['type']+')',value=a['label']) for a in parent['atoms']]
        self._prep_site_inputs={a['label']:dict(label=a['label'],element=a['type'],
            form_factor=a['type'] if '+' in a['type'] or '-' in a['type'] else '',lande_g='2') for a in parent['atoms']}
        points=context['banks'][0]['points']['candidates'];options=[]
        for row in points:
            vector=k_vector(row['k']);token=','.join(vector)
            if token not in {r['value'] for r in options}:
                options.append(dict(value=token,title='('+', '.join(vector)+')'+(' · '+', '.join(row.get('labels',[])) if row.get('labels') else '')))
        s.prep_k_options=options;s.prep_selected_k=[r['value'] for r in options]
        s.prep_inspected_banks=[dict(title=b['bank'],value=b['bank']) for b in context['banks']]
        s.prep_selected_banks=[b['bank'] for b in context['banks']];s.prep_context_ready=True
        self._preparation_scope_changed()
        if hasattr(self, 'apply_planning_preparation_intent'):
            self.apply_planning_preparation_intent(context)
        if not s.prep_busy:s.prep_message='Input inspection complete. Review the parent, banks and model scope below.'
        s.flush()

    def _scope_identity(self):
        s=self.server.state
        return digest([s.prep_reference,s.prep_kind,s.prep_selected_k,s.prep_opd_policy,s.prep_construct_limit])

    def _preparation_scope_changed(self,**_):
        self._prep_catalogs=[];self._prep_discovered_identity=None
        s=self.server.state;s.prep_discovery_rows=[];s.prep_discovery_ready=False;s.prep_candidate_count=0

    def _preparation_count_changed(self,**_):
        self.server.state.prep_candidate_count=sum(len(c['catalog']['candidates']) for c in self._prep_catalogs)*len(self.server.state.prep_selected_banks)

    def _preparation_profile_changed(self,**_):
        s=self.server.state;widget=getattr(self,'_prep_profile_upload',None)
        path=getattr(widget,'current_path',None)
        if path is None or str(path)!=s.prep_profile_path or path.is_symlink() or not path.is_file():
            self._prep_profile_handoff=None;return
        try:
            with path.open('rb') as stream:raw=stream.read(1024*1024+1)
        except OSError:
            self._prep_profile_handoff=None;return
        if len(raw)>1024*1024:self._prep_profile_handoff=None;return
        text=raw.decode('utf-8-sig',errors='replace')
        found=re.search(r'(?:^|[;\n])\s*Type\s*:\s*(PN[TC])\b',text,re.I)
        if found is None:found=re.search(r'^INS\s+HTYPE\s+(PN[TC])\b',text,re.I|re.M)
        kind=found[1].upper() if found else None
        reviewed=getattr(self,'_prep_profile_handoff',None)
        if (reviewed and reviewed['path']==str(path) and reviewed['kind']==kind
                and hashlib.sha256(raw).hexdigest()==reviewed['sha256']):
            # Trame executes upload change listeners on flush, after the
            # handoff has populated its reviewed range. Keep that range only
            # while this exact uploaded profile and native type still match.
            s.prep_grid_kind=kind
            return
        self._prep_profile_handoff=None
        if found:
            self._prep_range_axis='native';s.prep_range_coordinate='native';s.prep_range_message=''
            s.prep_grid_kind=kind
            s.prep_lower='10' if s.prep_grid_kind=='PNC' else '3000'
            s.prep_upper='160' if s.prep_grid_kind=='PNC' else '180000'

    def _preparation_range_coordinate_changed(self,**_):
        s=self.server.state;previous=self._prep_range_axis
        selected=s.prep_range_coordinate
        if selected==previous:return
        self._prep_range_axis=selected
        try:
            path=checked_upload(self._prep_profile_upload,s.prep_profile_path)
            values=convert_limits(path,kind=s.prep_grid_kind,
                bank=finite_number(s.prep_profile_bank,integer=True),source=previous,target=selected,
                lower=finite_number(s.prep_lower),upper=finite_number(s.prep_upper),expected_sha256=file_sha(path))
            s.prep_lower,s.prep_upper=[format(value,'.17g') for value in values]
            s.prep_range_message='Limits converted with the selected profile block. The calculation grid remains in native instrument coordinates.'
        except (ValueError,OSError) as exc:
            # Never relabel existing TOF values as Angstroms (or vice versa).
            s.prep_lower='';s.prep_upper=''
            s.prep_range_message='Enter both limits in the selected coordinate. '+str(exc)
        s.flush()

    def add_preparation_bank(self,**_):
        s=self.server.state
        try:
            if len(self._prep_banks)>=64:raise ValueError('One inspection supports up to 64 bank contexts')
            path=checked_upload(self._prep_profile_upload,s.prep_profile_path)
            if path.suffix.lower() not in {'.instprm','.prm','.ins','.inst'}:raise ValueError('Choose a supported GSAS-II instrument profile')
            checksum=file_sha(path);bank=finite_number(s.prep_profile_bank,integer=True)
            lower,upper=convert_limits(path,kind=s.prep_grid_kind,bank=bank,
                source=s.prep_range_coordinate,target='native',lower=finite_number(s.prep_lower),
                upper=finite_number(s.prep_upper),expected_sha256=checksum)
            grid=validate_grid(kind=s.prep_grid_kind,lower=lower,upper=upper,
                bins=finite_number(s.prep_bins,integer=True),bank=bank)
            label=s.prep_bank_label.strip() or path.stem+' · bank '+str(grid['bank'])
            if len(label)>100 or label in self._prep_banks:raise ValueError('Give each bank a unique name, up to 100 characters')
            destination=self._preparation_store().root/'uploads'/(uuid.uuid4().hex+path.suffix.lower())
            destination.parent.mkdir(parents=True,exist_ok=True);capture_file(path,destination,maximum=1024*1024,expected_sha256=checksum)
            self._prep_banks[label]=dict(instrument=destination,grid=grid)
            self._prep_bank_names[label]=path.name
            s.prep_bank_rows=[dict(label=k,profile=self._prep_bank_names.get(k,v['instrument'].name),bank=v['grid']['bank'],kind=v['grid']['kind'],
                range=native_range_label(v['grid'])) for k,v in self._prep_banks.items()]
            s.prep_range_message='Captured native calculation range: '+native_range_label(grid)+'. No measured data were resampled.'
            s.prep_bank_label='';s.prep_error='';self._preparation_inputs_changed()
        except ValueError as exc:s.prep_error=str(exc)
        s.flush()

    def remove_preparation_bank(self,label):
        if label in self._prep_banks:
            self._prep_banks.pop(label)
            self._prep_bank_names.pop(label,None)
            self.server.state.prep_bank_rows=[r for r in self.server.state.prep_bank_rows if r['label']!=label]
            self._preparation_inputs_changed()

    def inspect_preparation_inputs(self,**_):
        return self._prep_action(self._inspect_preparation_inputs(),'Inspecting the parent and bank profiles')

    async def _inspect_preparation_inputs(self):
        s=self.server.state;revision=self._prep_input_revision
        source=checked_upload(self._prep_parent_upload,s.prep_parent_path,maximum=10*1024*1024)
        inspect_cif_upload(source.read_bytes(),source.name)
        if not self._prep_banks:raise ValueError('Add at least one bank profile')
        store=self._preparation_store()
        key=await asyncio.to_thread(store.inspect,name=s.prep_name.strip()[:160]+' · input inspection',source=source,banks=copy.deepcopy(self._prep_banks))
        if revision!=self._prep_input_revision:
            self._prep_refresh();s.prep_message='Inputs changed. The captured plan was saved without starting jobs; inspect the current inputs again.';return
        await self._prep_start_inspection(key)

    async def _prep_start_inspection(self,key):
        s=self.server.state;store=self._preparation_store()
        s.prep_library=key;s.prep_reference=key;s.prep_tab='new';self._prep_refresh()
        await self._prep_resume_queue(key,
            message='Parent/profile inspection submitted. No experimental scans are being refined.')

    def inspect_preparation_library(self,**_):
        async def inspect():
            key=await asyncio.to_thread(self._preparation_store().inspect_from_library,self.server.state.prep_library)
            await self._prep_start_inspection(key)
        return self._prep_action(inspect(),'Inspecting the library’s captured parent and profiles')

    def add_preparation_k(self,**_):
        s=self.server.state
        try:
            vector=k_vector([v.strip() for v in s.prep_custom_k.split(',')]);token=','.join(vector)
            if token not in {r['value'] for r in s.prep_k_options}:
                s.prep_k_options=[*s.prep_k_options,dict(title='('+', '.join(vector)+') · supplied',value=token)]
            s.prep_selected_k=list(dict.fromkeys([*s.prep_selected_k,token]));s.prep_custom_k=''
            self._preparation_scope_changed();s.prep_error=''
        except ValueError as exc:s.prep_error=str(exc)

    def _preparation_site_selection_changed(self,**_):
        s=self.server.state;s.prep_site_rows=[copy.deepcopy(self._prep_site_inputs[label]) for label in s.prep_sites if label in self._prep_site_inputs]

    def set_preparation_ion(self,label,value):
        if label not in self._prep_site_inputs:return
        self._prep_site_inputs[label]['form_factor']=str(value).strip()[:32];self._preparation_site_selection_changed()

    def set_preparation_g(self,label,value):
        if label not in self._prep_site_inputs:return
        self._prep_site_inputs[label]['lande_g']=str(value).strip()[:32];self._preparation_site_selection_changed()

    def discover_preparation_models(self,**_):
        return self._prep_action(self._discover_preparation_models(),'Discovering the declared model families')

    async def _discover_preparation_models(self):
        s=self.server.state;reference=s.prep_reference;identity=self._scope_identity();kind=s.prep_kind
        if not s.prep_context_ready or not reference:raise ValueError('Complete a parent/profile inspection first')
        allowed={r['value'] for r in s.prep_k_options};selected=list(s.prep_selected_k)
        if not selected or len(selected)>128 or len(selected)!=len(set(selected)) or any(k not in allowed for k in selected):
            raise ValueError('Select a nonempty finite k scope from the displayed parent-basis options')
        client=PreparationDiscovery(self._preparation_store());catalogs=[];rows=[]
        for index,token in enumerate(selected):
            if identity!=self._scope_identity():return
            s.prep_message=f'Discovering family {index+1} / {len(selected)}: ({token}). No refinement has started.';s.flush()
            try:
                item=await asyncio.to_thread(client.discover,reference,kind,token.split(','),opd_policy=s.prep_opd_policy,
                    maximum=finite_number(s.prep_construct_limit,integer=True))
                catalog=item['catalog'];ready=catalog.get('coverage',{}).get('discovery_complete') is True
                if kind=='structural':require_structural_coverage(catalog,policy=s.prep_opd_policy)
                rows.append(dict(k='('+token+')',count=len(catalog['candidates']),state='Available' if ready else 'Incomplete discovery'))
                if ready:catalogs.append(item)
            except ValueError as exc:rows.append(dict(k='('+token+')',count=0,state=str(exc)))
            if identity==self._scope_identity():s.prep_discovery_rows=copy.deepcopy(rows);s.flush()
        if identity!=self._scope_identity():return
        self._prep_catalogs=catalogs;self._prep_discovered_identity=identity
        s.prep_discovery_ready=len(catalogs)==len(selected) and all(c['catalog']['candidates'] for c in catalogs)
        self._preparation_count_changed()
        s.prep_message=(('Review the structural scope and displacement/lattice limits, then prepare the selected models.'
                        if kind=='structural' else 'Review the scope and magnetic-site assumptions, then prepare the selected models.') if s.prep_discovery_ready
            else 'Some declared families are unavailable or empty. Review their messages; retry discovery or explicitly revise the selected scope.')

    def start_preparation_models(self,**_):
        return self._prep_action(self._start_preparation_models(),'Capturing and starting the selected preparation')

    async def _start_preparation_models(self):
        s=self.server.state
        if not s.prep_discovery_ready or self._prep_discovered_identity!=self._scope_identity():
            raise ValueError('Discover the currently selected model scope first')
        identity=self._prep_model_identity();sites=[]
        for label in s.prep_sites:
            row=self._prep_site_inputs.get(label)
            if row is None or not row['form_factor']:raise ValueError('Supply an ionic magnetic form factor for every selected site')
            sites.append(dict(label=label,form_factor=row['form_factor'],lande_g=finite_number(row['lande_g'])))
        store=self._preparation_store()
        key=await asyncio.to_thread(store.create_models,s.prep_reference,name=s.prep_name.strip(),kind=s.prep_kind,
            catalogs=copy.deepcopy(self._prep_catalogs),bank_labels=list(s.prep_selected_banks),sites=sites,
            maximum_moment=finite_number(s.prep_maximum_moment),mode_radius=finite_number(s.prep_mode_radius),
            cell_radius=finite_number(s.prep_cell_radius))
        if identity!=self._prep_model_identity():
            self._prep_refresh();s.prep_message='Setup changed. The captured model plan was saved without starting jobs; review the current settings.';return
        s.prep_library=key;s.prep_tab='libraries';self._prep_refresh()
        await self._prep_resume_queue(key,
            message='Preparation submitted. These are reusable model calculations, not experimental fit results.')

    def _prep_model_identity(self):
        s=self.server.state
        return digest([self._scope_identity(),s.prep_name,s.prep_selected_banks,s.prep_sites,
            [self._prep_site_inputs.get(label) for label in s.prep_sites],
            s.prep_maximum_moment,s.prep_mode_radius,s.prep_cell_radius])

    def _prep_start_driver(self):
        self._prep_stopping=False
        if self._prep_driver is None or self._prep_driver.done():
            self._prep_driver=self._prep_schedule(self._prep_drive(),'radar-preparation-queue')

    async def _prep_resume_queue(self,key,*,message='Preparation resumed. Completed results are retained; unfinished entries will continue.'):
        store=self._preparation_store();ready=True
        try:
            await asyncio.to_thread(store.start,key,
                maximum_jobs=finite_number(self.server.state.prep_parallel_jobs,integer=True))
        except CheckpointUploadPending:
            queue=store._queues.get(key)
            if queue is None or queue.snapshot()['paused']:raise
            # resume() already saved the local intent. The tick's own durable
            # checkpoint gate still prevents dispatch until the acknowledged
            # upload settles; continue watching that same queue and upload.
            ready=False
            message=('Galaxy is still saving the preparation checkpoint. The same checkpoint '
                     'and queue are being monitored. No replacement upload or calculation is being started.')
        if self.server.state.prep_library==key:self.server.state.prep_message=message
        self._prep_refresh()
        self._prep_start_driver()
        return ready

    async def _prep_queue_tick(self,key,queue):
        # A tick can wait for several acknowledged checkpoint uploads. Keep
        # reporting its persisted local state while the same operation runs;
        # never call tick again to obtain progress or repeat a submission.
        work=asyncio.create_task(asyncio.to_thread(queue.tick,
            maximum_submissions=1,maximum_replays=1),name='radar-preparation-tick')
        try:
            while not work.done():
                done,_=await asyncio.wait({work},timeout=PREPARATION_PROGRESS_SECONDS)
                if not done and self.server.state.prep_library==key:
                    try:self._prep_refresh()
                    except Exception as exc:
                        # A display failure must not orphan the owned work or
                        # lead the driver to start another tick around it.
                        self.server.state.prep_error=(
                            'Preparation progress could not refresh ('+type(exc).__name__+
                            '). The existing operation is still being monitored.')
                    self.server.state.flush()
            return await work
        except asyncio.CancelledError:
            # A running thread cannot be cancelled safely halfway through a
            # durable upload/dispatch. Let its existing operation settle.
            await asyncio.shield(work)
            raise

    async def _prep_drive(self):
        store=self._preparation_store();s=self.server.state
        while not self._prep_stopping:
            busy=False;recovering_any=False
            for key,queue in list(store._queues.items()):
                # A durable submission may include several slow Galaxy
                # uploads. Return to collection and UI refresh after each
                # one instead of hiding progress until every slot is filled.
                try:result=await self._prep_queue_tick(key,queue)
                except Exception as exc:
                    message='Preparation queue needs attention ('+type(exc).__name__+'). Existing Galaxy jobs were not restarted.'
                    self._prep_queue_errors[key]=message;s.prep_error=message
                    # A transient observation failure is not a terminal job.
                    # Keep polling the same handles without resubmitting them.
                    busy=busy or not isinstance(exc,ValueError)
                    s.flush();continue
                previous=self._prep_queue_errors.pop(key,None)
                if previous and s.prep_error==previous:
                    s.prep_error=next(reversed(self._prep_queue_errors.values()),'')
                from .preparation_labels import queue_activity
                activity=queue_activity(result['queue'])
                recovery=result.get('recovery',{})
                recovering=bool(recovery.get('remaining',0))
                recovering_any=recovering_any or recovering
                busy=busy or bool(activity['accepted'] or activity['reconciling']
                    or recovering or (not result['queue']['paused'] and not result['coverage']['complete']))
                if recovering and key==s.prep_library and not s.prep_busy:
                    s.prep_message=(f"Recovering saved results: {recovery['verified']} / {recovery['total']} checked. "
                        'Original results remain in Galaxy; no new calculations are being submitted.')
                if key in self._prep_recovering and not s.prep_busy and not recovering:
                    self._prep_recovering.discard(key)
                    if key==s.prep_library and not result['coverage']['complete']:
                        count=result['coverage']['counts']['prepared']
                        s.prep_message=f'Recovered {count} prepared entries from the original jobs. '+(
                            'Preparation remains paused. Resume pending work when ready.' if result['queue']['paused'] else
                            'Pending preparation is continuing.')
                if key==s.prep_reference and self._prep_loaded_reference!=key and result['coverage']['all_prepared']:
                    await self._prep_load_reference(key)
                if key==s.prep_library:
                    self._preparation_table_changed()
                    if result.get('blocked_training') and not result['active'] and not s.prep_busy:
                        s.prep_message='Ranking-model training is waiting for failed pattern blocks. Retry the entries needing attention, then resume preparation. Completed blocks remain available.'
                    elif result['coverage']['complete'] and not s.prep_busy:
                        if not result['coverage']['all_prepared']:
                            s.prep_message='Preparation stopped with entries needing attention. Successful sibling artifacts remain available.'
                        elif s.prep_library_kind=='Input inspection':
                            s.prep_message='Input inspection complete. Review the parent, banks and model scope in New preparation.'
                        else:
                            s.prep_message='Preparation complete. These calculations still need actual-scan compatibility checks before fitting.'
            self._prep_refresh();s.flush()
            if not busy:break
            # Saved results are already terminal: yield for UI updates, but
            # do not add the live-job polling delay between their checks.
            await asyncio.sleep(0 if recovering_any else 2)

    def _preparation_library_changed(self,**_):
        s=self.server.state;s.prep_page=1;s.prep_download_href='';s.prep_active_jobs=0;s.prep_job_status=''
        s.prep_training_record_open=False;s.prep_training_record=None
        if s.prep_library:self._preparation_store().registry.select(s.prep_library)
        elif self._preparation_workspace is not None:
            registry=self._preparation_workspace.registry
            if registry.selected_key():registry.clear_selection()
        invalidate = getattr(self, '_symmetry_unapprove', None)
        if callable(invalidate): invalidate()
        self._preparation_table_changed()

    def stop_using_preparation(self,**_):
        """Change future reuse without stopping jobs or deleting calculations."""
        s=self.server.state
        s.prep_library=''
        self._preparation_library_changed()
        s.prep_message='No library selected for new searches. Saved calculations and existing jobs remain available.'
        if hasattr(s,'sx_preparation_notice'):s.sx_preparation_notice=self._prepared_selection_caption()
        if hasattr(s,'webmon_preparation_notice'):s.webmon_preparation_notice=self._prepared_selection_caption()
        s.flush()

    def _sync_prepared_structural_scope(self,kinds):
        """Keep a selected trained library's finite candidate scope intact.

        The ordinary discovery policy is restored when that library is no
        longer selected. This changes only the unapproved setup draft.
        """
        s=self.server.state
        policy=getattr(s,'sx_opd_policy',None)
        enabled=bool({'structural-training','structural-ranking-model'}&set(kinds))
        if isinstance(policy,str):
            if enabled:
                if not getattr(s,'sx_stored_candidate_scope',False):
                    self._prep_structural_scope_previous=policy
                s.sx_opd_policy='all'
            else:
                previous=getattr(self,'_prep_structural_scope_previous',None)
                if previous is not None and policy=='all':s.sx_opd_policy=previous
                self._prep_structural_scope_previous=None
        s.sx_stored_candidate_scope=enabled

    def _sync_prepared_search_kind(self,kinds):
        """Match a newly selected, single-purpose library to its search form.

        Progress refreshes never undo a later explicit choice. Mixed libraries
        and parent-only inspections leave the current search kind unchanged.
        """
        s=self.server.state;key=s.prep_library
        if not key:
            self._prep_search_library=None
            return
        if key==getattr(self,'_prep_search_library',None):return
        current=getattr(s,'sx_kind',None)
        if current not in {'magnetic','structural'}:return
        kinds=set(kinds)-{'reference'}
        structural={'structural','structural-examples','structural-training','structural-ranking-model'}
        desired=('structural' if kinds and kinds<=structural else
                 'magnetic' if kinds=={'magnetic'} else None)
        if desired is None:return
        self._prep_search_library=key
        s.sx_kind=desired

    def _sync_prepared_reference_requirement(self,library=None):
        """Refresh a metadata hint without changing the selected reference."""
        s=self.server.state
        if not hasattr(s,'sx_reference_required'):return
        if library is None:
            self._prep_reference_hint=None
            s.sx_reference_required=False
            return
        rows=[row for row in library.document['entries']
              if row['model']['kind'] in {'structural-training','structural-ranking-model'}]
        key=(library.document['id'],tuple((row['id'],row['state'],
             tuple((item['path'],item['sha256']) for item in row.get('files',[]))) for row in rows))
        cached=getattr(self,'_prep_reference_hint',None)
        if cached is None or cached[0]!=key:
            from .prepared_reference import requires_measured_reference
            try:required=requires_measured_reference(library)
            except (OSError,ValueError):required=False  # Native admission remains mandatory.
            self._prep_reference_hint=(key,required)
        s.sx_reference_required=self._prep_reference_hint[1]

    def _capture_prepared_model_inputs(self,protocol,root):
        """Called off the UI thread before a new immutable source dispatch."""
        enabled=((protocol['kind']=='magnetic' and protocol['policy'].get('magnetic_optimizer')=='profiled_quadratic')
            or (protocol['kind']=='structural' and protocol['policy'].get('structural_optimizer')=='prepared_nonlinear'))
        if not enabled:return None
        from .prepared_structural_discovery import required_attachment
        try:
            document=self._capture_prepared_inputs(protocol,root)
        except (OSError,ValueError):
            required_attachment(protocol,root,None)
            raise
        required_attachment(protocol,root,document)
        return document

    def _capture_prepared_inputs(self,context,root):
        """Common selection for independent Model and Live request contracts."""
        from gpx_recipe.preparation.hints import read,capture
        saved=read(root,context)
        if saved is not None:return saved
        store=self._preparation_store()
        if not store.registry.selected_key():return None
        return capture(store.registry.get(),context,root)

    def _prepared_selection_caption(self):
        # A read-only Results/Live refresh must not create a runtime, registry
        # or filesystem workspace. Actual selection/capture opens that store
        # explicitly, including its durable saved selection when appropriate.
        if self._preparation_workspace is None:
            return 'Open Experiment preparation to choose or review a saved library. Model searches check compatibility before reuse.'
        try:
            registry=self._preparation_workspace.registry;selected=registry.selected_key()
            if not selected:
                return 'No preparation library selected. Model searches build the required physics when they run.'
            row=next(row for row in registry.summaries() if row['id']==selected)
            if not row['available']:raise ValueError('Selected preparation needs review')
            if {'structural-training','structural-ranking-model'}&set(row['kinds']):
                ranking=[entry for entry in registry.get(selected).document['entries']
                    if entry['model']['kind'] in {'structural-training','structural-ranking-model'}]
                ready=sum(entry['state']=='prepared' for entry in ranking)
                if ready<len(ranking):
                    failed=sum(entry['state'] in {'failed','cancelled','unsupported'} for entry in ranking)
                    return (f"Structural preparation: {row['name']} · {ready} / {len(ranking)} ranking models ready. "
                        +('Some models need attention. ' if failed else 'Training is not complete for every bank. ')
                        +'Open Experiment preparation to review progress. Only a completed model can support its bank’s discovery.')
                draft=getattr(self,'_symmetry_draft',None) or {}
                marker=draft.get('catalog',{}).get('provenance',{}).get('prepared_library')
                if (marker and marker['library_id']==row['library_id']
                        and draft.get('discovery_identity')==self._discovery_identity()):
                    admission=marker['admission']
                    return (f"Admitted trained library: {row['name']} · "
                        f"{len(admission['eligible_candidate_ids'])} / {len(admission['candidate_checks'])} candidates eligible · "
                        f"{len(admission['excluded_candidate_ids'])} excluded from this k · native context checks passed.")
                curves=('This library also contains native starting-curve entries; '
                        'each scan must pass their compatibility checks before reuse.'
                        if 'structural' in row['kinds'] else
                        'This library contains no prepared native starting curves.')
                return (f"Trained structural model: {row['name']}. "
                    'Compatible scans use its scores to prioritize the complete stored candidate scope. '
                    +curves)
            if 'structural' in row['kinds']:
                return (f"Prepared library: {row['name']} · {row['prepared']} / {row['total']} entries prepared. "
                    'Structural Model calculations check the current geometry and complete starting bank before reuse; changed contexts rebuild automatically.')
            if 'magnetic' not in row['kinds']:
                return (f"Prepared library: {row['name']}. This selection contains no magnetic scattering assets. "
                    'Magnetic model searches build the required physics when they run.')
            return (f"Prepared library: {row['name']} · {row['prepared']} / {row['total']} entries prepared. "
                'New magnetic Model and Live calculations check each scan’s compatibility before reuse.')
        except (OSError,ValueError):
            return 'The selected preparation needs review. Model searches can rebuild the required physics.'

    def _preparation_table_changed(self,**_):
        s=self.server.state
        s.prep_can_pause=False;s.prep_can_resume=False
        if not s.prep_library:
            self._sync_prepared_structural_scope(())
            self._sync_prepared_search_kind(())
            self._sync_prepared_reference_requirement()
            s.prep_entries=[];s.prep_table_count=0;s.prep_pages=1
            s.prep_coverage='';s.prep_library_kind='';s.prep_stage_rows=[];s.prep_active_jobs=0;s.prep_job_status=''
            return
        try:
            store=self._preparation_store()
            library=store.registry.get(s.prep_library);coverage=library.coverage();counts=coverage['counts']
            queue=store._queues.get(s.prep_library)
            queue_state=queue.snapshot() if queue else None
            from .preparation_labels import queue_activity,queue_activity_label
            s.prep_active_jobs=queue_activity(queue_state)['accepted']
            s.prep_job_status=queue_activity_label(queue_state,pending=counts['pending'])
            recovery=queue.recovery_progress(queue_state) if queue else None
            if recovery and recovery['remaining']:
                s.prep_job_status=(f"Recovering saved results: {recovery['verified']} / {recovery['total']} checked. "
                    'No new calculations are being submitted.')
            paused=queue_state['paused'] if queue_state else True
            from .preparation_labels import training_progress
            continuing=training_progress(library,queue_state)
            unfinished=bool(counts['pending'] or counts['preparing'])
            s.prep_can_pause=bool(unfinished and queue and not paused)
            from gpx_recipe.preparation.structural_dependencies import ready
            runnable=bool(counts['preparing'] or any(row['state']=='pending' and ready(library,row['model'])
                for row in library.document['entries']))
            s.prep_can_resume=bool(runnable and paused and not (recovery and recovery['remaining']))
            kinds={r['model']['kind'] for r in library.document['entries']}
            self._sync_prepared_structural_scope(kinds)
            self._sync_prepared_search_kind(kinds)
            self._sync_prepared_reference_requirement(library)
            s.prep_library_kind='Input inspection' if kinds=={'reference'} else 'Model preparation'
            if kinds=={'structural-ranking-model'}:s.prep_library_kind='Imported trained structural model'
            if library.document.get('storage'):s.prep_library_kind='Compiled model library'
            s.prep_coverage=f"{counts['prepared']} prepared · {counts['preparing']} in preparation · {counts['pending']} pending · {counts['failed']+counts['cancelled']+counts['unsupported']} need attention · {coverage['total']} total"
            if library.document.get('storage'):
                s.prep_coverage+=' · Compiled analysis copy; training arrays remain in the original preparation History.'
            titles={'reference':'Parent/profile inspection','magnetic':'Magnetic responses',
                'structural':'Native starting curves','structural-examples':'Training pattern blocks',
                'structural-training':'Ranking models','structural-ranking-model':'Imported ranking models'}
            s.prep_stage_rows=[dict(kind=kind,title=titles[kind],total=sum(r['model']['kind']==kind for r in library.document['entries']),
                prepared=sum(r['model']['kind']==kind and r['state']=='prepared' for r in library.document['entries']))
                for kind in titles if kind in kinds]
            from .preparation_labels import scope_labels,entry_label,native_entry_details,training_description,training_validation
            labels=scope_labels(library)
            text=str(s.prep_entry_search).strip().lower()[:200];rows=[]
            for row in library.document['entries']:
                model=row['model'];candidate=model.get('settings',{}).get('candidate',{})
                display=entry_label(model,labels)
                reason=row['reason']
                if library.document.get('storage') and model['kind']=='structural-examples':
                    reason=(reason+' ' if reason else '')+'Training arrays archived; checksums retained.'
                if model['kind']=='structural-training' and row['state']=='preparing' and not reason:
                    reason=continuing.get(row['id'],'Training preparation is in progress. Recover its saved queue to inspect Galaxy status.')
                if model['kind']=='structural-training' and row['state']=='pending' and not reason:
                    keys=model['settings']['dependencies']
                    completed=sum(library.row(key)['state']=='prepared' for key in keys)
                    reason=(('Training patterns ready. Resume preparation to start training.' if paused else
                             'Training patterns ready; waiting for a training slot.') if completed==len(keys) else
                            f'Waiting for native training patterns: {completed} / {len(keys)} blocks prepared.')
                    failed=sum(library.row(key)['state'] in {'failed','cancelled','unsupported'} for key in keys)
                    if failed:reason+=f" {failed} {'block needs' if failed==1 else 'blocks need'} attention before training can start."
                if s.prep_entry_filter!='all' and row['state']!=s.prep_entry_filter:continue
                if s.prep_stage_filter!='all' and model['kind']!=s.prep_stage_filter:continue
                if text and text not in (' '.join(display.values())+' '+model['bank']+' '+reason).lower():continue
                rows.append(dict(id=row['id'],bank=model['bank'],**display,state=row['state'],reason=reason,
                    has_training_record=row['state']=='prepared' and model['kind'] in {'structural-training','structural-ranking-model'}))
            s.prep_table_count=len(rows);s.prep_pages=max(1,math.ceil(len(rows)/25))
            page=min(max(1,finite_number(s.prep_page,integer=True)),s.prep_pages)
            if page!=s.prep_page:s.prep_page=page
            visible=rows[(page-1)*25:page*25]
            entries={row['id']:row for row in library.document['entries']}
            # Verify only the displayed page's small metadata, never every
            # model's numerical payload on each progress refresh.
            for row in visible:
                entry=entries[row['id']]
                native=native_entry_details(library,entry)
                row.update(entry_label(entry['model'],labels,dimensions=native['dimensions']))
                description=training_description(library,entry)
                if description:row['coordinates']=description
                row['validation']=training_validation(library,entry)
                row['rendering']=native['rendering']
            s.prep_entries=visible
        except (OSError,ValueError) as exc:
            self._sync_prepared_structural_scope(())
            self._sync_prepared_reference_requirement()
            s.prep_entries=[];s.prep_table_count=0;s.prep_pages=1;s.prep_stage_rows=[]
            s.prep_active_jobs=0;s.prep_job_status=''
            s.prep_error=str(exc)

    def show_preparation_training_record(self,entry_id,**_):
        key=self.server.state.prep_library
        async def show():
            from .preparation_training_record import describe
            if not key:raise ValueError('Select a preparation library first')
            library=self._preparation_store().registry.get(key);entry=library.row(entry_id)
            record=await asyncio.to_thread(describe,library,entry)
            if self.server.state.prep_library!=key or self.server.state.workspace_view!='preparation':
                self.server.state.prep_message='';return
            if record is None:raise ValueError('This entry has no completed model training record')
            self.server.state.prep_training_record_title=library.document['name']+' · '+entry['model']['bank']
            self.server.state.prep_training_record=record
            self.server.state.prep_training_record_open=True
            self.server.state.prep_message='Showing recorded model training; no calculation was submitted.'
        return self._prep_action(show(),'Reading the saved training record')

    def pause_preparation(self,**_):
        async def pause():
            try:await asyncio.to_thread(self._preparation_store().pause,self.server.state.prep_library)
            finally:self._prep_refresh()
            self.server.state.prep_message='Preparation paused. Acknowledged Galaxy jobs may finish; no new batches will be submitted.'
        return self._prep_action(pause(),'Pausing new preparation work')

    def resume_preparation(self,**_):
        async def resume():
            key=self.server.state.prep_library
            await self._prep_resume_queue(key)
        return self._prep_action(resume(),'Resuming pending preparation')

    def retry_preparation_entry(self,entry):
        async def retry():
            store=self._preparation_store();key=self.server.state.prep_library
            await asyncio.to_thread(store.registry.get(key).retry,entry)
            await self._prep_resume_queue(key,
                message='Retry requested. Completed results are retained; current job progress is shown below.')
        return self._prep_action(retry(),'Retrying the selected failed entry')

    def refresh_preparation_saved(self,**_):
        async def refresh():
            store=self._preparation_store()
            rows=await asyncio.to_thread(store.saved)
            s=self.server.state
            previous=getattr(self,'_prep_saved_records',{}).get(s.prep_saved,{})
            records={r['dataset_id']:r for r in rows}
            if s.prep_saved and s.prep_saved not in records:
                queue=previous.get('queue_id')
                replacements=[r['dataset_id'] for r in rows if queue and r.get('queue_id')==queue]
                s.prep_saved=replacements[0] if len(replacements)==1 else ''
            self._prep_saved_records=records
            self.server.state.prep_saved_options=[dict(title=r['name'],value=r['dataset_id']) for r in rows]
            archives=await asyncio.to_thread(self.service.search_history_datasets,query='',limit=200,include_generated=True)
            self.server.state.prep_history_archives=[dict(title=r.get('name') or r['id'],value=r['id']) for r in archives
                if r.get('state')=='ok' and (r.get('extension') or r.get('file_ext') or '').lower()=='zip']
            self.server.state.prep_message=(
                f"Found {len(rows)} saved preparation {'checkpoint' if len(rows)==1 else 'checkpoints'}. "
                'Select a checkpoint to recover its original jobs and results.' if rows else
                'No saved preparation checkpoints were found in this History.')
        return self._prep_action(refresh(),'Finding saved preparation in this History')

    def recover_preparation(self,**_):
        async def recover():
            key=await asyncio.to_thread(self._preparation_store().recover,identifier(self.server.state.prep_saved))
            self.server.state.prep_library=key;self.server.state.prep_tab='libraries';self._prep_refresh()
            self._prep_recovering.add(key)
            self.server.state.prep_message=(
                'Restored the saved queue. Checking its original jobs and artifacts; '
                'no new calculations will be submitted until you resume pending work.')
            self._prep_start_driver()
        return self._prep_action(recover(),'Recovering the original preparation jobs and artifacts')

    def import_preparation(self,**_):
        async def imported():
            s=self.server.state;store=self._preparation_store();owned=None
            try:
                if s.prep_import_source=='upload':path=checked_upload(self._prep_library_upload,s.prep_import_path,maximum=64*1024*1024)
                elif s.prep_import_source=='history':
                    if s.prep_history_archive not in {r['value'] for r in s.prep_history_archives}:raise ValueError('Select a ZIP from the current History list')
                    path=store.root/'imports'/(uuid.uuid4().hex+'.zip');path.parent.mkdir(parents=True,exist_ok=True);owned=path
                    await asyncio.to_thread(self.service._download_dataset,identifier(s.prep_history_archive),path,maximum_bytes=MAX_BYTES)
                else:raise ValueError('Choose a portable file or a ZIP in this History')
                result=await asyncio.to_thread(store.import_archive,path)
            finally:
                if owned is not None:owned.unlink(missing_ok=True)
            s.prep_library=result['library'];s.prep_message=result['message'];s.prep_tab='libraries';self._prep_refresh()
        return self._prep_action(imported(),'Importing a checked portable preparation library')

    def save_preparation_download(self,**_):
        key=self.server.state.prep_library
        service=self.service
        async def saved():
            s=self.server.state;store=self._preparation_store()
            download_url(service.galaxy_url,'validation')
            path=store.root/'exports'/(uuid.uuid4().hex+'.zip');path.parent.mkdir(parents=True,exist_ok=True)
            try:
                await asyncio.to_thread(store.registry.export,key,path)
                dataset=identifier(await asyncio.to_thread(service.upload_document,path,
                    label='RADAR-PD prepared library '+store.registry.get(key).document['id'],wait_ready=True))
            finally:path.unlink(missing_ok=True)
            if s.prep_library==key:
                s.prep_download_href=download_url(service.galaxy_url,dataset)
                s.prep_message=('The portable library is saved in this Galaxy History. Download it using the link below. '
                    'Completed training is exported as a compiled analysis copy; its original arrays stay in the preparation History.')
            else:
                s.prep_message='The previously selected library was saved in this Galaxy History.'
        return self._prep_action(saved(),'Saving the portable library to History')

    async def _preparation_shutdown(self):
        self._prep_stopping=True;store=getattr(self,'_preparation_workspace',None)
        if store:
            for queue in list(store._queues.values()):await asyncio.to_thread(queue.pause)
        task=getattr(self,'_prep_driver',None)
        if task is not None and not task.done():await task

    async def _clear_preparation_workspace(self):
        """After checkpointing, clear this experiment's setup and active reuse."""
        store=self._preparation_workspace
        registry=store.registry if store is not None else None
        # A reopened session may not have visited Preparation yet. Clear an
        # existing saved selection without creating an unused runtime or store.
        root=self._preparation_root()/'registry'
        if registry is None and (root/'registry.json').exists():
            registry=await asyncio.to_thread(PreparationRegistry,root)
        if registry is not None:
            await asyncio.to_thread(registry.clear_selection)
        tasks=[task for task in self._prep_tasks if not task.done()]
        for task in tasks:task.cancel()
        if tasks:await asyncio.gather(*tasks,return_exceptions=True)
        self._prep_tasks.clear();self._prep_driver=None
        self._preparation_workspace=None
        self._prep_banks={};self._prep_bank_names={};self._prep_queue_errors={};self._prep_recovering=set()
        self._prep_context=None;self._prep_catalogs=[];self._prep_discovered_identity=None
        self._prep_site_inputs={};self._prep_loaded_reference='';self._prep_return=None
        self._prep_profile_handoff=None;self._prep_range_axis='native';self._prep_input_revision+=1
        self._prep_search_library=None
        self._prep_saved_records={}
        self._sync_prepared_reference_requirement()
        for key,value in self._prep_reset_values.items():
            setattr(self.server.state,key,copy.deepcopy(value))
