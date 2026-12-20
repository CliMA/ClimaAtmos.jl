# Architecture

The viewer has two parts.
The packer, in Julia, reads the NetCDF output of the simulations of one build,
and writes a viewer directory: a static page, a manifest, and the reduced arrays of every variable.
The page, in JavaScript, reads that directory from the server that serves it,
and draws the figures with Plotly.
The packer runs in a step of the build or on a person's computer.
The page runs in the browser, and no code runs on the server.
`docs/format.md` describes the viewer directory, which is the only interface between the two parts.

## Packer

The modules are in `src/`, in the order in which `src/OutputViewer.jl` includes them.
Each module depends only on the modules before it.

| Module      | What it does                                                                                                                                                                                                                                                                                                                                                                                                                       |
|:----------- |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Records`   | The values that the packer writes into its documents and notes: a number or `nothing`, the first line of an error, and the size of a file as Buildkite writes it.                                                                                                                                                                                                                                                                  |
| `Kernels`   | The reductions: the area-weighted horizontal mean and the mean over the first dimension, each of which can leave out a repeated last longitude, the statistics of the finite values, and the statistics of a difference.                                                                                                                                                                                                           |
| `Blob`      | Writes arrays into one byte buffer, each at an offset that is a multiple of 8 and compressed where that makes it smaller, the maps in a chunk for each time, and reads them back.                                                                                                                                                                                                                                                  |
| `Reduce`    | Reads one NetCDF variable and writes its coordinates, its products (`series`, `columns`, `zonal`, `section`, `maps`), its statistics, its checksum and its checks, in the order that the page reads them. `reduce_run` reduces every file of a simulation, names each variable by the stem of its file name, reads the period, the reduction and the levels from that name with ClimaAnalysis, and lists what it left out and why. |
| `Pack`      | Finds the NetCDF files of a simulation, loose or in `nc_files.tar`, and writes `data/<key>.json` and the blob of each simulation under a directory tree, with the checks of each variable in the entry of the simulation.                                                                                                                                                                                                          |
| `Compare`   | Compares every variable with the variable of the same id in each baseline, and removes from a baseline the arrays that are identical to the build's.                                                                                                                                                                                                                                                                               |
| `Buildkite` | Reads the public JSON documents of a Buildkite pipeline without a token: builds, jobs and artifacts. It also finds the build of the pull request merged last into `main`, and the builds of the earlier pushes of a pull request.                                                                                                                                                                                                  |
| `Viewer`    | Writes a viewer directory: the page, the simulations of the build, each baseline, the comparisons, and the manifest, whose entries for the build and its jobs it makes. It also words the annotation that links the page from the build.                                                                                                                                                                                           |
| `Fetch`     | Downloads the NetCDF artifacts of a public build into a cache, in the layout that `Pack` reads, and chooses and downloads the baselines of a build: the reference of `main` or a build of it, and the newest build of an earlier push of a pull request that was not canceled and has output.                                                                                                                                      |
| `CI`        | Describes the running build from the environment of the Buildkite agent and from the list of its artifacts, and finds the newest reference of `main` in the reproducibility store of ClimaAtmos.                                                                                                                                                                                                                                   |

The packer reports its progress and what it left out with the logging macros of Julia, `@info`
and `@warn`, and the notes of the page say what a reader needs to know.

There are two entry points, which both read their options with `OutputViewer.options`, choose
their baselines with `Fetch.choose_baselines`, and call `Viewer.write_viewer`:

  - `bin/pack.jl` packs a public build on a person's computer with `Fetch.public_viewer`, with
    the build of `main` at the merge base of the build as its reference, and the baselines that
    `Fetch` downloads.
  - `ci/viewer.jl` packs the running build in its viewer step (see `docs/ci.md`), from the artifacts
    that `ci/output_viewer.sh` downloads, with the reference of `main` that `CI.main_reference`
    finds, and writes the annotation of the build.
    With `--build N`, it packs public build N with `Fetch.public_viewer` in place of the running
    build.

`write_viewer` runs these steps:

 1. Copy `site/` into the directory.
 2. Pack every simulation of the build into `data/`.
 3. Pack the same simulations of each baseline into `baseline/` or `previous/`, with a manifest of
    their own.
 4. Compare every variable with each baseline, and write the result into the descriptions of the
    build and into the manifest entries of its simulations.
 5. Remove from each baseline the arrays of the variables that are identical to the build's.
 6. Write `manifest.json`.

A failure is kept as small as possible.
A variable that does not read is listed as left out, and the other variables of its file are
packed.
A file that does not open, or a tarball that does not unpack, is listed as left out, and the other
files of the simulation are packed.
A simulation whose packing fails gets an entry without variables, with the reason.
A baseline that cannot be read is left out, with a sentence in the `notes` of the manifest.
A build without any output that could be read gets a page without a baseline, whose overview says
that no simulation left output that could be read.

## Page

The page is `site/index.html`, `site/viewer.css`, and the ES modules in `site/js/`.
It uses no build step and no package; Plotly comes from a CDN with an integrity hash.
It needs import maps and `DecompressionStream`, which Safari 16.4, Chrome 89 and Firefox 113 and
later have; the menus show the item under the pointer from Safari 17, Chrome 114 and Firefox 125,
and are native selects before.
Where the address of the page has a token, `index.html` requests the stylesheet with it, and the
modules through an import map that gives each module the token (see `docs/ci.md`).
The list of modules in `index.html` names every file of `site/js/`, which `test/site.test.mjs`
checks.

The modules in the first table neither read the page nor use the network, so the tests in
`test/site.test.mjs` run them under node on packed output.

| Module         | What it does                                                                                                                                                                                                                               |
|:-------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `format.js`    | Text for numbers, units, times, heights and distances, and counted nouns.                                                                                                                                                                  |
| `kernels.js`   | Index arithmetic and statistics on typed arrays in column-major order, as `Kernels` does in Julia.                                                                                                                                         |
| `blob.js`      | Decodes the description and the blob of a simulation into variables with typed arrays, inflating the arrays that the packer compressed, and locates the maps of one time in the blob.                                                      |
| `kinds.js`     | The kind of a variable (`series`, `profile`, `map`, `map3d`, `section`, `columns`) and the panels that each kind gets.                                                                                                                     |
| `compare.js`   | The status of a variable and of a simulation against a baseline, from the manifests, the comparison of two decoded products, and the class of the size of a difference on the overview.                                                    |
| `catalog.js`   | Groups the variables of a simulation into quantities, with their members and output variants, and searches them by approximate name; places the simulations of a build against the quantities of their output, by topic, for the overview. |
| `pressure.js`  | The mean pressure of a simulation at each level, from its output pfull, and a variable on that pressure in place of height.                                                                                                                |
| `style.js`     | The colors of the two themes, the colormaps, the common layout, and the linear and logarithmic scales.                                                                                                                                     |
| `geo.js`       | Coastlines from TopoJSON, latitude and longitude lines, the cells of a grid as polygons, the projections, the copies of a map that covers every longitude, and the cubed-sphere net.                                                       |
| `figures.js`   | The figures other than maps, each a function of decoded variables and options that returns `{ data, layout, caption }`, and the color ranges that the figures share.                                                                       |
| `maps.js`      | The map of a variable at one level and time, on its grid, around the globe, on a projection or on the cubed-sphere net.                                                                                                                    |
| `sentences.js` | The sentences of the view of a variable: its statistics, its comparison with the baseline, its checks, and the comparison of the map on screen.                                                                                            |

The modules in the second table make the page.

| Module        | What it does                                                                                                                                                                                                                 |
|:------------- |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dom.js`      | Helpers to build the page from HTML strings, with every value escaped, and the menus, which the browser draws as popovers and which show the item under the pointer, or native selects where the browser has no Popover API. |
| `prefs.js`    | Values kept in the browser between visits.                                                                                                                                                                                   |
| `settings.js` | The display settings, such as the scales, the held range and the colormaps, with their defaults, kept with `prefs.js`.                                                                                                       |
| `net.js`      | Fetches a file with progress, and turns a failed fetch into a sentence for the reader.                                                                                                                                       |
| `progress.js` | The loading bar at the top of the page.                                                                                                                                                                                      |
| `access.js`   | The token that goes with each request for a file of the page, the time left to read the data, and the button that opens the page again.                                                                                      |
| `store.js`    | The data of the viewer directory: the manifests, the selected baseline, the arrays, fetched when a view needs them and kept, and the mean pressure of a simulation.                                                          |
| `state.js`    | The store, and the state of the page and of the simulation on screen, such as the theme and the selected point.                                                                                                              |
| `overview.js` | The header and the overview of the build: the table of changes by simulation and quantity, the problems, the table of all output, and the jobs.                                                                              |
| `sidebar.js`  | The list of simulations and the list of variables, with their searches.                                                                                                                                                      |
| `plots.js`    | The panels of the figures: their captions, which keep the height of their longest text, and their plots, which keep the zoom of the reader where asked.                                                                      |
| `display.js`  | The Display panel of a variable and the buttons of the toolbar that return a setting.                                                                                                                                        |
| `variable.js` | The view of one variable: its comparison, its toolbar, its figures, and the probe of a point.                                                                                                                                |
| `app.js`      | Starts the page and shows the view that the address names.                                                                                                                                                                   |

The address of the page names the view: `#` the overview, `#<simulation>` a simulation, and
`#<simulation>/<variable>` a variable.
A change of the address redraws the view, so the browser's back button and a copied link work.
A view that a newer view replaced can still be loading; it draws nothing once it is no longer on
screen.

Every figure function takes its options as its last argument, and the modules of the first table
keep no state between calls other than caches keyed by their inputs.
The options are the theme, the scales of values and of heights, the range held while the reader
steps through times and heights, the colormaps and bounds, and the grid and coastlines of maps.
The view of a variable builds them from the settings, with the vertical scale in effect, which is
logarithmic on the mean pressure.
The same variable with the same options therefore gives the same figure, whatever was drawn
before.

The head of `index.html` starts to load the modules and the manifest of the build while Plotly
loads, and the page reads the manifests of the baselines at the same time.
The page fetches the description of a simulation when it opens the simulation.
It fetches each variable with an HTTP range request for its span of the blob, and the maps of
one time with one more request, and inflates the arrays that the packer compressed with the
`DecompressionStream` of the browser.
The store keeps every variable it fetched and keeps maps up to 256 MB, dropping the maps used
longest ago first.
After a map is drawn, the store fetches the maps of the next and of the previous time.
Each range answer reports the size of the whole blob, and the store compares it with the size in
the description.
A difference means that the directory was packed again while the page was open, and the page then
asks the reader to reload it rather than read values at the wrong offsets.

## Tests

| Command                                           | What it checks                                                                                                                                                                                                                 |
|:------------------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `julia --project=test test/runtests.jl [ATMOS]`   | The packer, on synthetic simulations, broken and missing output, and the reference store of the ClimaAtmos checkout `ATMOS`. It writes `test/fixture/`, a viewer directory with a variable of every kind, for the other tests. |
| `node --test test/site.test.mjs`                  | The data and figure modules of the page under node, on the fixture and on a packed build.                                                                                                                                      |
| `CHROME=<chromium> node --test test/page.e2e.mjs` | The page in a headless Chromium, as a reader uses it, with no error reported by the page.                                                                                                                                      |
| `bash test/ci/rehearse.sh STORE ATMOS OUT`        | The CI step, `ci/output_viewer.sh`, with a stand-in for `buildkite-agent`, on the artifacts under `STORE`.                                                                                                                     |

The names of the tests, which the commands print, say what each checks.
The node tests need Node 22 or later, and read the viewer directory at `$VIEWER_OUTPUT`, such as
one that `bin/pack.jl` writes, or the fixture where it is not set.
`test/page.e2e.mjs` takes the path of a Chromium binary, such as Chrome for Testing or the
`chrome-headless-shell` that Playwright installs, and writes screenshots to `$SHOTS` when it is set.
The workflow runs it with Google Chrome, which also requests a favicon, unlike the headless shell.
`test/Project.toml` is the environment of the Julia tests, lighter than the `.buildkite` environment
of ClimaAtmos and with its compat bounds.
The test of the reference store reads `reproducibility_tests/reproducibility_utils.jl` of the
ClimaAtmos checkout given as the argument, by default the checkout that holds this directory.
`.github/workflows/output_viewer.yml` runs the Julia tests in that environment, and the node and
browser tests, when a file of the viewer, `reproducibility_utils.jl` or the workflow changes.
