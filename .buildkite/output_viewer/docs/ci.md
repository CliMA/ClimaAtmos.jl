# The viewer step in CI

A step near the end of a ClimaAtmos build packs the NetCDF output of the build into a viewer
directory and uploads it as artifacts of that step.
Buildkite serves the page from its artifact host, and an annotation on the build page links to it.
No token, server or relay is involved.

## What the step does

The step ":mag: Output viewer" of `.buildkite/full_pipeline.yml` runs `ci/output_viewer.sh`, which
runs these commands:

 1. List the artifacts of the build with `buildkite-agent artifact search`.
 2. Download every `*/output_active/nc_files.tar` and every loose `*/output_active/*.nc`.
    Most jobs upload their output in a tarball; some upload loose files, and some both.
 3. Upload `viewer/index.html`, so that the address of the page is known.
 4. Pack the build and its baselines into `viewer/` with `ci/viewer.jl`.
 5. Upload the rest of `viewer/`, and add an annotation to the build with a link to the page.

`ci/viewer.jl` finds two baselines.

  - The reference of `main` is the reference published last among those with the highest
    reference counter in the reproducibility store, which `compute_bins` of
    `reproducibility_tests/reproducibility_utils.jl` finds; the time of publication is that of its
    commit directory in the store. If its reference counter differs from that of the pull
    request, as for a pull request that changes the output on purpose, the page says so. The store
    holds output only for the jobs with a reproducibility bundle, so the other simulations have no
    `main` baseline in CI.
  - The previous push is the newest build of an earlier commit of the pull request that was not
    canceled and has output for the simulations of this build, among at most five builds. The
    commits come from the GitHub API without a token, which allows 60 requests an hour, one
    commit at a time, and the output from the public Buildkite pages. A force push removes the
    earlier commits, and with them this baseline.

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

| Case                                                     | What the page shows                                                                                |
|:-------------------------------------------------------- |:-------------------------------------------------------------------------------------------------- |
| A job failed before it uploaded output                   | The job, with its state, in the job table of the overview, and no simulation for it.               |
| A job uploaded no NetCDF file                            | The same.                                                                                          |
| No job uploaded a NetCDF file                            | A page with the job table and the note that no simulation left output.                             |
| A tarball is cut short, as a failed upload leaves it     | The simulation, with no variables, the note "no output could be read", and the reason on its page. |
| A NetCDF file does not open                              | The other files of the simulation, and the file under "Left out" with the reason.                  |
| A variable does not read                                 | The other variables of the file, and the variable under "Left out" with the reason.                |
| No reference of `main` exists                            | The previous push as the only baseline, and a note.                                                |
| A job lists a simulation whose output failed to download | The simulation, with no variables and the reason on its page.                                      |
| The job list cannot be read                              | The jobs named by their id, with an unknown state, and a note.                                     |
| A baseline cannot be found, fetched or read              | The other baselines, and a note that names the baseline and the reason.                            |

The job table leaves out the job of the viewer step and the attempts that a retry replaced.
A job that has not finished when the step reads the job list, such as the staging of the
reproducibility results, counts as not finished, not as failed.
If the step cannot write the page at all, it adds a warning annotation to the build that points to
the log of its job.

## What the page can read

Buildkite serves an HTML artifact from `web.buildkiteartifacts.com` as a page.
When a person opens it from the build page, Buildkite sets a cookie for the artifact host that
lets the page read the other artifacts of the same job for ten minutes.
The page reads `manifest.json`, `data/`, and the directories `baseline/` and `previous/` of the
baselines by relative address, with HTTP range requests, so that it fetches only the bytes of the
variables on screen.
It reads nothing else from Buildkite, and it cannot read the artifacts of another job or build,
because the cookie is limited to its own job and the Buildkite pages send no CORS headers.

The page sends two requests to other sites: one to `cdn.jsdelivr.net` for Plotly, which the
browser checks against an integrity hash in `index.html`, and one to `cdn.plot.ly` for the
coastlines, a JSON file of coordinates.
The page builds its HTML with every value escaped, so a variable name or a commit message in the
output cannot inject a script.
The redirect from buildkite.com to the artifact host has a token in the address of the page, from
which the page reads when its access ends.
The header shows the time left, quietly until the last two minutes, and a "Refresh access" button
that opens the page again through its buildkite.com address, for another ten minutes.
The page keeps the view across that reload: the address names the simulation and the variable,
and the session storage of the tab keeps the mode, the level, the time and the selected point.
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
