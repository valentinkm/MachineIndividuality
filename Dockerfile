# Analysis environment for the MachineIndividuality pipeline (src/analysis/).
#
# The image installs exactly the package builds listed in conda-linux-64.lock,
# the same file the environment of record was created from. It contains the
# code but no data: mount the cleaned ratings and an output directory at run
# time (see REPLICATION.md).
#
# Build (the lock is linux-64 only, so build for amd64 on any host):
#   docker build --platform linux/amd64 -t machine-individuality:lmm-fix .

FROM mambaorg/micromamba:2.4.0-ubuntu24.04@sha256:ceec699e85f0b71a489a3e10fe21b614d34bf33d6f8a9e8a0cd14a9a779a818d

COPY --chown=$MAMBA_USER:$MAMBA_USER conda-linux-64.lock /tmp/conda-linux-64.lock
RUN micromamba install -y -n base --file /tmp/conda-linux-64.lock \
    && micromamba clean --all --yes

# One thread per process: BLAS/OpenMP threading changes floating-point
# summation order, and the pipeline parallelises across norms instead.
# The R/Python user-library variables keep packages from a mounted home
# directory out of the session.
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    R_DATATABLE_NUM_THREADS=1 \
    R_LIBS_USER=/nonexistent \
    R_PROFILE_USER=/nonexistent \
    R_ENVIRON_USER=/nonexistent \
    PYTHONNOUSERSITE=1 \
    LC_ALL=C.UTF-8 \
    TZ=UTC \
    MAMBA_DOCKERFILE_ACTIVATE=1

WORKDIR /work
COPY --chown=$MAMBA_USER:$MAMBA_USER src /work/src
COPY --chown=$MAMBA_USER:$MAMBA_USER resources /work/resources
COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml conda-linux-64.lock /work/

# The base image's entrypoint activates the environment before any command.
CMD ["bash", "src/analysis/run_pipeline_server.sh", "--help"]
