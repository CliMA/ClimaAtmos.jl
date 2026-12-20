#!/bin/bash
# Rehearse the output viewer step, ci/output_viewer.sh, on this computer.
# A stand-in for buildkite-agent (test/ci/buildkite-agent) serves the artifacts under STORE and
# copies the uploads to OUT/uploads, so the step runs as on an agent, without Buildkite.
#
#     bash test/ci/rehearse.sh STORE ATMOS OUT [BUILD [ARGUMENT...]]
#
# STORE holds the artifacts of a build as <key>/output_active/<file>; to rehearse failures, put a
# cut nc_files.tar or a file that is not NetCDF there.
# ATMOS is a ClimaAtmos checkout whose `.buildkite` environment is instantiated.
# BUILD, by default 0, is the number of a build of clima/climaatmos-ci whose public job list names
# the jobs; the stand-in names the job of an artifact job-<key>, so a real build lists its jobs
# without their output.
# OUT receives the log of the step, step.log, the page as uploaded, uploads/viewer, and the
# directory the step runs in.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
store="$(cd "$1" && pwd)"
atmos="$(cd "$2" && pwd)"
mkdir -p "$3"
out="$(cd "$3" && pwd)"
build="${4:-0}"
# The arguments after BUILD go to the step, such as --build N to show another build.
extra=("${@:5}")

# The step writes viewer/ into the directory it runs in, here a directory beside the uploads
# that links the parts of the ClimaAtmos checkout that the step reads.
mkdir -p "$out/atmos" "$out/uploads"
ln -sfn "$atmos/.buildkite" "$out/atmos/.buildkite"
ln -sfn "$atmos/reproducibility_tests" "$out/atmos/reproducibility_tests"

cd "$out/atmos"
env PATH="$here:$PATH" FAKE_STORE="$store" FAKE_UPLOADS="$out/uploads" \
    BUILDKITE_ORGANIZATION_SLUG=clima BUILDKITE_PIPELINE_SLUG=climaatmos-ci \
    BUILDKITE_BUILD_NUMBER="$build" BUILDKITE_JOB_ID=job-viewer \
    BUILDKITE_PULL_REQUEST=false BUILDKITE_BRANCH=rehearsal BUILDKITE_COMMIT=0000000 \
    BUILDKITE_MESSAGE="Rehearsal of the output viewer step" \
    BUILDKITE_BUILD_URL="https://buildkite.com/clima/climaatmos-ci/builds/$build" \
    bash "$here/../../ci/output_viewer.sh" ${extra[@]+"${extra[@]}"} > "$out/step.log" 2>&1 && status=0 || status=$?
tail -n 12 "$out/step.log"
echo "the step exited with $status; the page is in $out/uploads/viewer"
exit "$status"
