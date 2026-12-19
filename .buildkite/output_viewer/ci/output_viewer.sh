#!/bin/bash
# The commands of the output viewer step (see docs/ci.md): pack the NetCDF output of this build
# into a page, upload the page as artifacts of this job, and link it from the build.
#
# The step runs after every simulation job, failed or not. It writes a page from whatever output
# the jobs left: a job without output, a file that does not read, and a baseline that is missing
# are listed on the page and do not stop the step. If the page cannot be written at all, the step
# says so in an annotation of the build.
#
# The step runs in the ClimaAtmos checkout, whose `.buildkite` environment has JSON and
# NCDatasets.
set -euo pipefail

viewer_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -r "$work"' EXIT
mkdir -p "$work/tree"

fail() {
    buildkite-agent annotate --style warning --context output-viewer \
        "The output viewer could not be written; the log of the <a href=\"#$BUILDKITE_JOB_ID\">output viewer job</a> gives the reason."
    exit 1
}

# The artifacts of the build. The agent expands the escapes of the format itself, and rejects a
# format that holds a literal newline.
buildkite-agent artifact search "**" --allow-empty-results \
    --format '%j\t%i\t%s\t%p\n' > "$work/artifacts.tsv" || fail

# The NetCDF output of the simulations, as archives or as loose files. A download exits with an
# error when nothing matches, and when some of the files fail to download after the others did.
# Either way the step continues, and the page lists each simulation whose output is missing.
for pattern in "*/output_active/nc_files.tar" "*/output_active/*.nc"; do
    buildkite-agent artifact download "$pattern" "$work/tree" ||
        echo "the download of $pattern found nothing or failed in part; the page lists what is missing"
done

# Upload the page first, so that the manifest can give its address to the Copy link button.
mkdir -p viewer
cp "$viewer_dir/site/index.html" viewer/index.html
buildkite-agent artifact upload "viewer/index.html" || fail
id="$(buildkite-agent artifact search "viewer/index.html" --step "$BUILDKITE_JOB_ID" \
    --format '%i\n' | sed -n 1p)" || fail
url="https://buildkite.com/organizations/$BUILDKITE_ORGANIZATION_SLUG/pipelines/$BUILDKITE_PIPELINE_SLUG/builds/$BUILDKITE_BUILD_NUMBER/jobs/$BUILDKITE_JOB_ID/artifacts/$id"

# ci/viewer.jl finds the reference of main and the build of the previous push itself, so that a
# baseline it cannot find becomes a note on the page.
julia --color=yes --project=.buildkite "$viewer_dir/ci/viewer.jl" \
    --artifacts "$work/artifacts.tsv" --tree "$work/tree" --self-url "$url" --out viewer ||
    fail

# The rest of the page and the data, each directory only where it exists.
paths="viewer/*.css;viewer/js/*.js;viewer/manifest.json"
for dir in data baseline previous; do
    [ -d "viewer/$dir" ] && paths="$paths;viewer/$dir/**/*"
done
buildkite-agent artifact upload "$paths" || fail

buildkite-agent annotate --style info --context output-viewer \
    "The <a href=\"$url\">output viewer</a> shows the NetCDF output of this build and compares it with main and with the previous push, where they have output."
