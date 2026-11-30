# Provisional scan integration

The source review used `webmon-deployment-ready` at `d340e26`, including its
uncommitted feature files, copied into an isolated worktree based on NOVA 0.5.34.
The source snapshot and per-file hashes are retained outside this repository in
`audit/2026-11-01/integration-review/webmon-source-snapshot`.

## Boundaries

* `gpx_recipe.live` owns reduced-data parsing, native profile kernels, conditional
  posterior calculations, and scientifically verified artifact export. It
  imports no NOVA UI or Galaxy service. Magnetic candidate construction calls the
  same `gpx_recipe.symmetry.native_magnetic.simulate` implementation used by model
  campaigns.
* `radar_pd_nova.webmon` owns source discovery, observation queue, UI and lifecycle.
  Old scientific module paths are compatibility aliases, not implementations.
* Capturing a scan does not authorize a refinement. A user selects and reviews a
  nuclear checkpoint. A stream follows one acquisition/configuration, retaining
  one active revision and one latest pending revision. Cumulative snapshots
  replace the observation likelihood; they are never added together.
* The main Live monitor attaches the independent snapshot polling loop. Pausing
  monitoring stops new enrollment. Clearing or closing the session also cancels
  the owned poll and calculation tasks. An authenticated Galaxy session can browse the current POWGEN IPTS without a
  prebuilt science manifest; explicit server contexts remain available for local replay.
* Local native commands require `local_replay=true`. NDIP uses a bounded
  Galaxy request packet and optional response-cache HDA. A deployed immutable
  worker and reviewed native preparation are required before scientific submission. No Docker
  socket, GSAS interpreter, or arbitrary browser command is granted to NOVA.

## Artifact identity

`magnetic-refinement.gpx` is a construction checkpoint. It is never presented as
an inferred fit. `posterior-maximum.gpx` is a separate artifact containing the
selected posterior maximum and current cumulative observations, retaining masks,
limits and fixed nuclear parameters. It is reopened through the native adapter
and checked against the plotted native curve and weights before it is exposed.
The receipt includes both project hashes, snapshot/reference revisions, posterior
and kernel hashes, and the mapped site moments. Inherited covariance is cleared:
this file is a conditional estimate, not a native least-squares convergence claim.

The selected posterior project can be explicitly handed to the existing
Refinement workspace with a distinct source ID. Historical completed revisions
remain reviewable after a newer snapshot arrives, but they are visibly stale and
are not accepted as the current source for a new stream. While the next revision
is preparing, the last verified result and its identity remain visible.

## Native runtime

Production accepts the shared build-time-corrected GSAS-II source hash
`2921902f1bb5c55b74fa0f07f3c0ebe0cdb35d372a932d1f7e5b0d03e63dfc31`
without changing native functions at runtime. The earlier Mac/pilot correction
adapter is retained solely behind `RADAR_PD_LOCAL_EXPERIMENTAL_BACKEND=1`, for
explicit local experimental replay. It is not a route to change old immutable
campaigns or their protocol identity.

The v4 build patch extends nuclear powder Friedel-intensity averaging and the
off-diagonal Uij derivative factor to PXC. PNC/PNT and single-crystal behavior
is preserved. Old v3 source/function fingerprints are rejected by current
runtime guards; inherited v3 images require an exact build-time migration.
Prepared profiles, starting banks and checkpoints remain bound to their
original native and package identities and are not silently requalified.
This correction alone does not admit X-ray preparation, measured ranking,
variable-cell PXC derivatives or every X-ray instrument configuration.

## Remaining integration gates

A production resolver must supply verified physical bank, reduction configuration,
export geometry, instrument profile, sample identity and acquisition epoch. The
current archived run-summary lookup is insufficient to prove that all of these
remain fixed. A changed producer epoch, grid, bank, sample or reduction must close
an active stream and require a new review. The server must provide an isolated
per-history source manifest and private archive/job roots.

The Galaxy adapter persists each request packet/result manifest to History,
uses `submit_utility` for shared admission, and recovers ambiguous submissions
without duplicate dispatch. Its CLI is `python -m gpx_recipe.live.galaxy_worker
packet.zip work result.zip cache.zip [--cache previous.zip]`. Inputs are
`packet`, optional `response_cache`, and `dispatch_key`; outputs are
`result_bundle`, `response_cache_output`, and the `verified_projects` collection. The production image/tool definition is
provided by the combined integration release. The local
process adapter is intentionally refused for a production context. The feature
does not yet advertise a production-ready scientific endpoint merely because its
panel is visible.

Counting advice and phase exclusion remain disabled. Supplied reduced-data
variances omit shared nuclear/reference and cross-bin covariance. Passing a
replica agreement screen does not establish correct magnetic structure, global
convergence or valid stopping-time uncertainty.

## Production setup path

1. Start the normal POWGEN Live monitor and open **In-progress scans**.
2. Load published sources from the existing Refinement catalog and select the
   nuclear GPX. Inspect it through the existing native inspection workflow.
3. Record an explicitly checked producer mapping. This remains a user-reviewed
   mapping, not a claim of calibration by the software.
4. Open **Set magnetic models in Refinement**. The existing Luna/native/Bilbao
   workflow supplies the parent, site form factors, k and selected candidates.
   No separate credentials or duplicate model-discovery code is introduced.
5. Return to the live tab, review those settings, and prepare the live models in
   Galaxy. This imports one native TOF histogram, retains the nuclear model,
   sample/instrument profiles and exclusions, and uses the overlap between the
   existing fitted interval and the live snapshot. Optional existing
   scale/background transfer is explicit.
6. Inspect and accept the returned fixed-response checkpoint. Conditional
   analysis and subsequent cumulative revisions use the Galaxy worker. Every
   verified posterior GPX is separately published in `verified_projects`, and
   its exact HDA, not the nuclear parent's HDA, is used for further Refinement.

The stream is intentionally pinned to one run. Viewing a newer run does not
change which data is being analyzed. A new run/configuration needs review;
provisional revisions never enter the completed-acquisition transition timeline.

## 0.7.69 preparation and validation reporting

The structural preparation path can reuse checked constant-wavelength neutron
peak responses for eligible batches with at least 32 points sharing the exact
cell and profile context. Unsupported contexts retain original native rendering.
Saved rendering details distinguish anchors, reuse, checks and fallback work.
This is a bounded PNC preparation optimization, not a general training speed or
experimental accuracy claim. PNT behavior and the corrected PXC native checks
remain in place.

The training record now describes selected-checkpoint validation readiness.
A constant top-1 prediction that misses incompatible validation targets is
reported explicitly. Missing or insufficient evidence is separate. This advisory
does not discard native candidates, change ranking, or certify learned accuracy.

| Component | Version |
| --- | --- |
| Interactive | 0.7.69 |
| Analyze | 0.5.62 |
| Library Builder | 0.3.32 |
| Model Campaign | 0.3.23 |
| Live Snapshot | 0.1.26 |
| Reviewed Refinement | 0.3.32 |
| CUDA training | 0.1.20 |
| CUDA acceptance | 0.1.20 |

Analyze and CUDA tool definitions are deployment-owned. Their versions and the
four matching image digests are staged only after the corresponding image
qualification. Existing XML image references are not new release evidence.
The GSAS-II GUI image and unrelated tools do not change.

NDIP, Models and preparation-CUDA must each pass the explicit installed PNC
native gate and the existing PXC gate before publication. The PNC test uses
public invented inputs, one CPU, 8 GiB, a 180-second body limit and a 210-second
outer limit. It retains bounded numerical evidence and checks exact parity and
fallback behavior. The NOVA image runs source/UI contracts; it does not run this
native calculation. Source and synthetic tests alone do not qualify new images.
