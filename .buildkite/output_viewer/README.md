# Output viewer

A page that shows the NetCDF output of the simulations of one Buildkite build of ClimaAtmos and
compares it with the output of `main` and of the previous push of the pull request.
A step near the end of the build reduces the output with Julia and uploads the page and its data
as artifacts of that step, so Buildkite serves the page.
No API token, server or relay is involved; the page uses only the token of ten minutes that
Buildkite puts in the address of the page.

  - `docs/ci.md` describes the step, when it runs, what it does with failed jobs and missing output,
    and what the page can read.
  - `docs/architecture.md` describes the modules of the packer and of the page, and the tests.
  - `docs/format.md` describes the viewer directory that the packer writes and the page reads.

## What the page shows

  - A switch between the baselines: `main`, and the previous push of the pull request, which shows
    what the last push changed.
  - An overview, in this order:
      + a table of the changes against the baseline.
        It has one row per simulation with a variable that differs or that the baseline does
        not have, with the count of those variables and the largest difference with its
        variable.
        It has one column per quantity that changed, grouped by topic; a quantity holds its
        updraft and environment parts, and a tendency all its processes.
        A cell that differs is shaded by its largest difference as a fraction of the range of
        its field, in five classes, and hatched where the size is not known or lies outside the
        plotted values.
        A screen of 600 pixels or less keeps only the simulations and their counts;
      + the simulations whose output could not be read in full;
      + the variables with non-finite values or values outside their physical bounds, with those
        that the baseline does not have listed first and the others folded, by simulation;
      + a table of every simulation against every quantity, with the same cells and without the
        counts, folded where a baseline is selected and left out on a screen of 600 pixels or
        less;
      + a table of the jobs with their states and their run times against the baseline.
  - For one simulation, a browser of its variables in the left column: quantities by topic under
    their long names, with a search box that matches names approximately (`/` focuses it, or the
    simulation filter on the overview), a switch that keeps only the quantities that differ from
    the baseline, and an order with the largest difference first.
    The grid mean, updraft and environment of a quantity are one entry, and so are the processes of
    a tendency; the reduction, the output period and output on pressure levels are chosen beside
    the figures.
  - For one variable, the statistics of both builds and of their difference, and figures with a
    switch between this build, the baseline and their difference:
      + a time series: the domain mean against time, with the difference below;
      + a profile: height against time, and the profile at the selected time;
      + a map: the field at the selected time, and the area-weighted mean against time;
      + a 3-D field: a map at the level and time chosen with two sliders, the zonal mean, and the
        area-weighted mean at that level;
      + a section: the field at the selected time, and the domain mean against time;
      + output at columns: the same figures as a profile, for the selected column.

A toolbar above the figures holds the choice of this build, the baseline or the difference, and
the level, the column and the time.
On a screen at least 901 pixels wide and 700 pixels high, the toolbar stays at the top of the
window while the figures scroll under it.
A click on a map selects a point and shows its profile and its time series in both builds, or
their difference in Difference mode; the point stays while the variable changes.
A map on the longitude-latitude grid that covers every longitude continues around the globe as it
is dragged east or west; to zoom it, choose the zoom button in the row of buttons that Plotly shows
over the figure under the pointer.
The zonal mean and the profile at the point mark the level of the map, and the time series mark
its time; a click on any of them moves the map there.

The Display button of the toolbar opens the settings of how the figures look:
  - Values on a logarithmic scale: the value axis of a line plot, and the colors of a map or a
    section, where a difference takes a signed logarithmic scale; a quantity with negative values
    is shown by its magnitude.
  - The vertical axis: height, linear or logarithmic, or, for a simulation that writes pfull, its
    mean pressure, the horizontal mean of pfull over the output times at each level, on a
    logarithmic axis in hPa.
  - The range of the axes and colors of a figure that steps through times or heights: fitted to
    each time, held over all times (the default), or held over all times and heights. A
    difference map holds the largest difference that the packer recorded for its level, or for
    the whole field.
  - The colormap (a diverging one for differences), reversed or not, and the range of the colors,
    set by hand for each colored figure, which also sets the value axis of the profiles and of
    the plots at a point; an empty minimum or maximum, or Auto, keeps the automatic range, which
    the empty fields show as a hint.
  - For a map, the projection, with the common ones first: the longitude-latitude grid, the
    cubed sphere and three maps of the whole globe, then globes that turn when dragged, with
    views over the North Pole and the South Pole, then nine less common maps of the whole globe
    and eight unusual ones; and coastlines and latitude and longitude lines over the data, both
    off at first.
    The cubed sphere shows the six panels of the cubed-sphere grid of ClimaCore, with the
    numbers that ClimaCore gives them.
    The four panels on the equator lie in a row from the panel centered on 90 degrees west, and
    the polar panels lie above and below panel 1.
    Each pixel has the color of the nearest cell of the longitude-latitude output, so the figure
    does not show the values on the grid of the model.
  - Whether the zoom of time, height and the map stays when the variable changes, off at first; a
    value axis always fits the values of its own variable.

The menus of the colormap and of the projection show the item under the pointer, or the item
that the arrow keys reach, in the figures at once; the item clicked, or chosen with Enter, is
kept, and the figures return to the earlier choice when the menu closes without one.
A difference that is zero everywhere is drawn in the middle color of its colormap, so that a
point can still be selected on its map.

A logarithmic scale and a range set by hand show as buttons in the toolbar that undo them.
The Display button is marked while any of its settings differs from its default.
Restore the defaults returns every setting to its default and the color range of every variable to
automatic.
A range set by hand stays with its variable while the page is open.

Each variable opens at its last output time.
An average, a maximum or a minimum is named by its window, such as "averaged over 14 to 15
hours", and an instant by its time.
The left and right arrow keys step through time.
The header switches the theme between the system setting, light and dark.
On a narrow screen, such as a phone, the lists of simulations and variables fold away behind a
button above the view.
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

  - `--main reference`, the default, uses the build of `main` at the merge base of the build:
    the build of the pull request merged last before the pull request of the build branched off.
    On `main`, ClimaAtmos skips its simulations and publishes the output of the build of that
    pull request as the reference, and the comparison then shows what the pull request changed.
    `--main N` uses build `N`, and `--main none` none.
  - `--previous auto`, the default, adds the newest build of an earlier head of the same pull
    request that was not canceled and has output.
    The earlier heads are the commits of the pull request on GitHub and the commits that its
    force pushes replaced, which the timeline of the pull request keeps.
    `--previous N` uses build `N`, and `--previous none` none.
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
The Julia tests write `test/fixture/`, a viewer directory of synthetic simulations, and the node
tests check that the page reads the same values from it at the same indices.
With `VIEWER_OUTPUT` set to a viewer directory, such as one that `bin/pack.jl` writes, the checks
of every variable of a packed build and the browser test read that directory instead of the
fixture.
`.github/workflows/output_viewer.yml` runs the first four commands when a file of the viewer
changes, and `docs/architecture.md` lists what each command checks.
