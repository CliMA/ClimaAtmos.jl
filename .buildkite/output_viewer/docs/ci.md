# The viewer step in CI

A step near the end of a ClimaAtmos build packs its NetCDF output into a viewer directory,
and uploads the directory as artifacts of that step.
Buildkite serves the page from its artifact host, and an annotation on the build page links to it.
No API token, server or relay is involved; the page uses only the token of ten minutes that
Buildkite puts in the address of the page.

## What the step does

The step ":mag: Output viewer" of `.buildkite/full_pipeline.yml` runs `ci/output_viewer.sh`, which
runs these commands:

 1. List the artifacts of the build with `buildkite-agent artifact search`.
 2. Download every `*/output_active/nc_files.tar` and every loose `*/output_active/*.nc`.
    Most jobs upload their output in a tarball; some upload loose files, and some both.
 3. Upload `viewer/index.html`, so that the address of the page is known.
 4. Pack the build and its baselines into `viewer/` with `ci/viewer.jl`, which also writes the
    annotation of the build: a link to the page and the baselines that it compares with.
 5. Upload the rest of `viewer/`, the stylesheet, the modules, the manifests and the data of the
    build and its baselines, with the patterns `viewer/**/*.css`, `viewer/**/*.js`,
    `viewer/**/*.json` and `viewer/**/*.bin`, in which `**` also matches no directory; then add
    the annotation to the build.

`ci/viewer.jl` finds two baselines with `Fetch.choose_baselines`, which `bin/pack.jl` uses as well.

  - The reference of `main` is the reference published last among those with the highest
    reference counter in the reproducibility store.
    `compute_bins` of `reproducibility_tests/reproducibility_utils.jl` finds them, and the time
    of publication is that of the commit directory of a reference in the store.
    If the reference counter differs from that of the pull request, as for a pull request that
    changes the output on purpose, the page says so.
    The store holds output only for the jobs with a reproducibility bundle, so the other
    simulations have no `main` baseline in CI.
  - The previous push is the newest build of an earlier head of the pull request that was not
    canceled and has output for the simulations of this build.
    The earlier heads are the commits of the pull request and the commits that its force pushes
    replaced, which GitHub keeps in the timeline of the pull request, ordered by the time at which
    each became the head; a force push therefore keeps this baseline.
    The search reads at most the twenty newest earlier heads and downloads at most five builds.
    The heads come from the GitHub API without a token, which allows 60 requests an hour, one
    head at a time, and the output comes from the public Buildkite pages.

The arguments of `ci/output_viewer.sh` go to `ci/viewer.jl`.
With `--build N`, the step shows public build N of the same pipeline in place of its own build,
for example to demonstrate the page on a pull request that changes the output:

    command: "bash .buildkite/output_viewer/ci/output_viewer.sh --build N --main M --previous P"

The step then downloads the output of build N and of its baselines from Buildkite's public pages,
and the annotation names build N.
Without `--main M`, the reference of `main` is the build of `main` at the merge base of build N,
which takes a few requests to the GitHub API.

## When the step runs

The step follows the `wait` with `continue_on_failure: true` that comes after the simulation jobs.
It runs beside the steps that print the tables of the reproducibility tests and of the
performance, and before the plain `wait` that comes before the staging of the reproducibility
results.
It is a soft fail, so its failure does not fail the build, but the staging and the end of the
build wait for it.

A failed simulation job does not stop the step.
A canceled job stops it, because Buildkite does not pass a `wait` with `continue_on_failure: true`
after a cancelation.
The build then gets no page, and the steps beside the viewer step do not run either.
A retry of the canceled job lets the build continue.

## Failed jobs and missing output

The step writes a page from whatever output the jobs left.

| Case                                                     | What the page shows                                                                                               |
|:-------------------------------------------------------- |:----------------------------------------------------------------------------------------------------------------- |
| A job failed before it uploaded output                   | The job, with its state, in the job table of the overview, and no simulation for it.                              |
| A job uploaded no NetCDF file                            | The same.                                                                                                         |
| No job uploaded a NetCDF file                            | A page with the job table and the note that no simulation left output.                                            |
| A tarball is cut short, as a failed upload leaves it     | The simulation, with no variables, the note "no output could be read", and the reason on its page.                |
| A NetCDF file does not open                              | The other files of the simulation, and the file with its reason in a folded note on the page of the simulation.   |
| A variable does not read                                 | The other variables of the file, and the variable with its reason in a folded note on the page of the simulation. |
| No reference of `main` exists                            | The previous push as the only baseline, and a note.                                                               |
| A job lists a simulation whose output failed to download | The simulation, with no variables and the reason on its page.                                                     |
| The job list cannot be read                              | The jobs named by their id, with an unknown state, and a note.                                                    |
| A baseline cannot be found, fetched or read              | The other baselines, and a note that names the baseline and the reason.                                           |

The job table leaves out the job of the viewer step and the attempts that a retry replaced.
A job that has not finished when the step reads the job list, such as the staging of the
reproducibility results, counts as not finished, not as failed.
If the step cannot write the page at all, it adds a warning annotation to the build that points to
the log of its job.

## What the page can read

Buildkite serves an HTML artifact from `web.buildkiteartifacts.com` as a page.
When a person opens it from the build page, Buildkite redirects to the address of the page with a
token, `?jwt=...`, and sets a cookie for the artifact host.
Either lets a request read the artifacts of the same job for ten minutes.
Safari does not send the cookie, whose `Path` does not start with `/`.
The page therefore sends the token of its address with each request for its own files.
`index.html` writes the token into the address of the stylesheet and into an import map of the
modules, and `js/net.js` adds it to each fetch.
The page reads `manifest.json`, `data/`, and the directories `baseline/` and `previous/` of the
baselines by relative address, with HTTP range requests, so that it fetches only the bytes of the
variables on screen.
It reads nothing else from Buildkite, and it cannot read the artifacts of another job or build,
because the token and the cookie are limited to its own job and the Buildkite pages send no CORS
headers.
The token goes to no other site: the page adds it only to addresses on its own host, and its
referrer policy, `no-referrer`, keeps the address of the page out of every request.

The page sends requests to two other sites.
It loads Plotly from `cdn.jsdelivr.net`, and the browser checks it against an integrity hash in
`index.html`.
It loads the outlines of the continents from `cdn.plot.ly`, a JSON file of coordinates that the
page draws as coastlines and that Plotly reads itself for a projected map.
The page builds its HTML with every value escaped, so a variable name or a commit message in the
output cannot inject a script.

The page reads from the token the time at which its access ends.
The header shows the time left, quietly until the last two minutes, and a "Refresh access" button
that opens the page again through its buildkite.com address, for another ten minutes.
The page keeps the view across that reload: the address names the simulation and the variable,
and the session storage of the tab keeps the mode, the level, the time, the column, the color
ranges set by hand and the selected point.
A reload of the page in the browser does not renew the access, because it reuses the token.

## The link on the pull request

The `comment` job of `.github/workflows/docs.yml`, which posts the address of the preview of the
documentation on a pull request, also gives the address of the latest Buildkite build of the
branch.
That address redirects to the build, whose annotation links the page.
A link to the page itself needs the id of its artifact, which exists only once the step has run.

## Questions

Can the page load any build?
No.
The page of one build reads only the artifacts of its own job, so it shows one build and the
baselines packed with it.
`bin/pack.jl` packs any build of a public pipeline on a person's computer, including a build that
is still running.

Can the page show output before every simulation job has finished?
No.
The step packs once, after the simulation jobs.

## Rehearse the step

`test/ci/rehearse.sh` runs `ci/output_viewer.sh` on a person's computer, with a stand-in for
`buildkite-agent`:

```sh
bash test/ci/rehearse.sh STORE <ClimaAtmos checkout> OUT
```

`STORE` holds the artifacts as a build has them, `<key>/output_active/<file>`.
To rehearse a failure, put a cut `nc_files.tar` or a file that is not NetCDF there.
The stand-in serves these files as the artifacts of the build, each of a job named `job-<key>`.
As the agent does, it expands the escapes of a `--format`, rejects a format with a literal newline,
scopes a search to the job given with `--step`, and exits with an error when a search or a
download finds nothing.
The page as uploaded is then in `OUT/uploads/viewer`; serve it with
`node bin/serve.mjs OUT/uploads/viewer`.
