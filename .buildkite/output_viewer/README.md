# Output viewer

A page that shows the NetCDF output of the simulations of one Buildkite build of ClimaAtmos and
compares it with the output of `main` and of the previous push of the pull request.
A step near the end of the build reduces the output with Julia and uploads the page and its data
as artifacts of that step, so Buildkite serves the page.
No token, server or relay is involved.

  - `docs/ci.md` describes the step, when it runs, what it does with failed jobs and missing output,
    and what the page can read.
  - `docs/architecture.md` describes the modules of the packer and of the page, and the tests.
  - `docs/format.md` describes the viewer directory that the packer writes and the page reads.

## What the page shows

  - A switch between the baselines: `main`, and the previous push of the pull request, which shows
    what the last push changed.
  - An overview: one row per simulation and one column per variable; a cell that differs is shaded
    by its largest difference as a fraction of the field's range, on a logarithmic scale.
    A list of the variables with non-finite values or values outside their physical bounds puts
    first those that the baseline does not have.
    A table of the jobs gives their states and their run times against the baseline.
  - For one simulation, a browser of its variables in the left column: quantities by topic under
    their long names, with a search box that matches names approximately (`/` focuses it), a switch
    that keeps only the quantities that differ from the baseline, and an order with the largest
    difference first.
    The grid mean, updraft and environment of a quantity are one entry, and so are the processes of
    a tendency; the reduction and the output period are chosen beside the figures.
  - For one variable, the statistics of both builds and of their difference, and figures with a
    switch between this build, the baseline and their difference:
      + a time series: the domain mean against time, with the difference below;
      + a profile: height against time, and the profile at the selected time;
      + a map: the field at the selected time, and the area-weighted mean against time;
      + a 3-D field: a map at the level and time chosen with two sliders, the zonal mean, and the
        area-weighted mean at that level;
      + a section: the field at the selected time, and the domain mean against time;
      + output at columns: the same figures as a profile, for the selected column.

A click on a map selects a point and shows its profile and its time series in both builds; the
point stays while the variable changes.
Maps on longitude and latitude can be drawn on the longitude-latitude grid or in the Robinson,
Mollweide, Natural Earth or orthographic projection.
Coastlines and latitude and longitude lines can be drawn over the data; both start switched off.
Values can be shown on a logarithmic scale: the value axis of a line plot, and the colors of a map
or a section, where a difference takes a signed logarithmic scale; a quantity with negative values
is shown by its magnitude.
Height or pressure can be shown on a logarithmic axis.
Colored figures take a colormap (a diverging one for differences), reversed or not, and bounds set
by hand; empty bounds, or Auto, keep the automatic range, which the bound fields show as a hint.
Each variable opens at its last output time.
The left and right arrow keys step through time.
The header switches the theme between the system setting, light and dark.
The address of a view, such as `#baroclinic_wave/ta_1d_average`, opens that view directly, and
Copy link copies it.
Buildkite lets the page read its data for ten minutes at a time; the header shows the time left,
and Refresh access opens the page again where it was, for another ten minutes.

## Pack and serve a public build

The commands of this section and of the tests run in `.buildkite/output_viewer` of a ClimaAtmos
checkout.
Pack a build of a public pipeline and its baselines with the `.buildkite` environment of the
checkout, and serve the result:

```sh
julia --project=.. bin/pack.jl --build 33458
node bin/serve.mjs scratch/viewer-33458 --port 8766
```

Then open [http://127.0.0.1:8766](http://127.0.0.1:8766).
`bin/serve.mjs` listens on 127.0.0.1 only and answers range requests, as Buildkite's artifact host
does, so the page loads one variable at a time.
With `--site site`, it serves the page from `site/` of this directory instead of the copy in the
viewer directory, so that a change to the page shows on reload.
The page needs a server, because browsers refuse `fetch` for files opened from disk.

`bin/pack.jl` takes these options:

  - `--main latest-merged`, the default, uses the build of the pull request that was merged last,
    because on `main` ClimaAtmos skips its simulations and publishes the output of that pull
    request's build as the reference; `--main N` uses build `N`, and `--main none` none.
  - `--previous auto`, the default, adds the newest build of an earlier commit of the same pull
    request that was not canceled and has output, found from the commits of the pull request on
    GitHub; a force push removes the earlier commits from that list. `--previous N` uses build
    `N`, and `--previous none` none.
  - `--only REGEX` restricts the simulations by name.
  - `--out DIR`, by default `scratch/viewer-<build>`, is the viewer directory.
  - `--cache DIR`, by default `scratch/cache`, keeps the downloads.
  - `--pipeline ORG/SLUG`, by default `clima/climaatmos-ci`, and `--repo OWNER/NAME`, by default
    `CliMA/ClimaAtmos.jl`, name the pipeline and its GitHub repository.

The packer reads the build without a token through the JSON documents that the Buildkite web pages
load.
Buildkite does not document these documents, and they can change.

## Tests

```sh
julia --project=test -e 'using Pkg; Pkg.instantiate()'
julia --project=test test/runtests.jl
node --test test/site.test.mjs
CHROME=<chromium binary> node --test test/page.e2e.mjs
bash test/ci/rehearse.sh STORE ../.. OUT
```

`test/Project.toml` is the environment of the Julia tests, with the compat bounds of `.buildkite`;
`--project=..` runs them as well.
The node tests need Node 22 or later.
The Julia tests write `test/fixture/`, a viewer directory of a synthetic simulation, and the node
tests check that the page reads the same values from it at the same indices.
With `VIEWER_OUTPUT` set to a viewer directory, such as one that `bin/pack.jl` writes, the checks
of every variable of a packed build and the browser test read that directory instead of the
fixture.
`.github/workflows/output_viewer.yml` runs the first four commands when a file of the viewer
changes, and `docs/architecture.md` lists what each command checks.
