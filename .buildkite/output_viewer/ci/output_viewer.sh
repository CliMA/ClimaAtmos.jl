#!/bin/bash
# The commands of the output viewer step (see docs/ci.md): pack the NetCDF output of this build
# into a page, upload the page as artifacts of this job, and link it from the build.
#
# The step runs after every simulation job, failed or not.
# It writes a page from whatever output the jobs left: a job without output, a file that does not
# read, and a baseline that is missing are listed on the page and do not stop the step.
# If the page cannot be written at all, the step says so in an annotation of the build.
#
# The step runs in the ClimaAtmos checkout, whose `.buildkite` environment has the packages
# that the viewer imports, those of test/Project.toml.
# Its arguments go to ci/viewer.jl, such as `--build N --main M --previous P`, which shows public
# build N with its baselines in place of this build.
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

# The artifacts of the build.
# The agent expands the escapes of the format itself, and rejects a format that holds a literal
# newline.
buildkite-agent artifact search "**" --allow-empty-results \
    --format '%j\t%i\t%s\t%p\n' > "$work/artifacts.tsv" || fail

# With `--build N`, the step shows public build N of the same pipeline in place of this build (see
# ci/viewer.jl), and downloads its output itself.
showing_another=0
case " $* " in *" --build "*) showing_another=1 ;; esac

# The NetCDF output of the simulations, as archives or as loose files.
# A download exits with an error when nothing matches, and when some of the files fail to download
# after the others did.
# Either way the step continues, and the page lists each simulation whose output is missing.
[ "$showing_another" = 1 ] || for pattern in "*/output_active/nc_files.tar" "*/output_active/*.nc"; do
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
# It also writes the annotation of the build, which names the baselines that the page compares with.
julia --color=yes --project=.buildkite "$viewer_dir/ci/viewer.jl" \
    --artifacts "$work/artifacts.tsv" --tree "$work/tree" --self-url "$url" --out viewer \
    --annotation "$work/annotation.html" "$@" || fail

# The rest of the page and the data of the build and of its baselines.
buildkite-agent artifact upload "viewer/**/*.css;viewer/**/*.js;viewer/**/*.json;viewer/**/*.bin" ||
    fail
cat "$work/annotation.html" | buildkite-agent annotate --style info --context output-viewer
