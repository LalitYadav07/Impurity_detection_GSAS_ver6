FROM ghcr.io/lalityadav07/impurity_detection_gsas_ver6@sha256:608dfdece7bf37d2541867440bdb6366676d420c16313ab964fda4ec24c87aef
USER root
COPY tests/gpx_recipe/pxc_candidate_patch.py /opt/radar-diagnostics/pxc_candidate_patch.py
RUN python /opt/radar-diagnostics/pxc_candidate_patch.py --receipt /opt/radar-diagnostics/PXC-PATCH.json
