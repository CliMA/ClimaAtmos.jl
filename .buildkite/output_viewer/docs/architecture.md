# Architecture

The viewer has two parts.
The packer, in Julia, reads the NetCDF output of the simulations of one build and writes a viewer
directory: a static page, a manifest, and the reduced arrays of every variable.
The page, in JavaScript, reads that directory from the server that serves it and draws the figures
with Plotly.
The packer runs in a step of the build or on a person's computer.
The page runs in the browser, and no code runs on the server.
`docs/format.md` describes the viewer directory, which is the only interface between the two parts.

## Packer

The modules are in `src/`, in the order in which `src/OutputViewer.jl` includes them.
Each module depends only on the modules before it.

| Module      | What it does                                                                                                                                                                                                                                                         |
|:----------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Kernels`   | The reductions: the area-weighted horizontal mean, the mean over the first dimension, the statistics of the finite values, and the statistics of a difference.                                                                                                       |
| `Blob`      | Writes arrays into one byte buffer, each at an offset that is a multiple of 8, and returns the reference that the page reads it by.                                                                                                                                  |
| `Reduce`    | Reads one NetCDF variable and writes its products (`series`, `columns`, `zonal`, `section`, `maps`), its statistics, its checksum and its checks. `reduce_run` reduces every file of a simulation and lists what it left out and why.                                |
| `Pack`      | Finds the NetCDF files of a simulation, loose or in `nc_files.tar`, and writes `data/<key>.json` and the blob of each simulation under a directory tree.                                                                                                             |
| `Compare`   | Compares every variable with the variable of the same id in each baseline, and removes from a baseline the arrays that are identical to the build's.                                                                                                                 |
| `Buildkite` | Reads the public JSON documents of a Buildkite pipeline without a token: builds, jobs and artifacts. It also finds the build of the pull request merged last into `main`, and the builds of the earlier pushes of a pull request.                                    |
| `Viewer`    | Writes a viewer directory: the page, the simulations of the build, each baseline, the comparisons, and the manifest.                                                                                                                                                 |
| `Fetch`     | Downloads the NetCDF artifacts of a public build into a cache, in the layout that `Pack` reads, and finds and downloads the baselines of a build: a build of `main`, and the newest build of an earlier push of a pull request that was not canceled and has output. |
| `CI`        | Describes the running build from the environment of the Buildkite agent and from the list of its artifacts, and finds the newest reference of `main` in the reproducibility store of ClimaAtmos.                                                                     |

There are two entry points, which both call `Viewer.write_viewer`:

  - `bin/pack.jl` packs a public build on a person's computer, with the baselines that `Fetch`
    finds and downloads.
  - `ci/viewer.jl` packs the running build in its viewer step (see `docs/ci.md`), from the artifacts
    that `ci/output_viewer.sh` downloads, with the reference of `main` that `CI.main_reference`
    finds and the previous push that `Fetch.previous` finds.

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

The modules in the first table neither read the page nor use the network, so the tests in
`test/site.test.mjs` run them under node on packed output.

| Module       | What it does                                                                                                                         |
|:------------ |:------------------------------------------------------------------------------------------------------------------------------------ |
| `format.js`  | Text for numbers, units, times, heights and distances, and counted nouns.                                                            |
| `kernels.js` | Index arithmetic and statistics on typed arrays in column-major order, as `Kernels` does in Julia.                                   |
| `blob.js`    | Decodes the description and the blob of a simulation into variables with typed arrays, and locates the maps of one time in the blob. |
| `kinds.js`   | The kind of a variable (`series`, `profile`, `map`, `map3d`, `section`, `columns`) and the panels that each kind gets.               |
| `compare.js` | The status of a variable and of a simulation against a baseline, from the manifests, and the comparison of two decoded products.     |
| `catalog.js` | Groups the variables of a simulation into quantities, with their members and output variants, and searches them by approximate name. |
| `style.js`   | The colors of the two themes, the colormaps, the common layout, and the linear and logarithmic scales.                               |
| `geo.js`     | Coastlines from TopoJSON, latitude and longitude lines, the cells of a grid as polygons, and the projections.                        |
| `figures.js` | The figures, each a function of decoded variables and options that returns `{ data, layout, caption }`.                              |

The modules in the second table make the page.

| Module        | What it does                                                                                                                                 |
|:------------- |:-------------------------------------------------------------------------------------------------------------------------------------------- |
| `dom.js`      | Helpers to build the page from HTML strings, with every value escaped.                                                                       |
| `prefs.js`    | The choices kept in the browser between visits.                                                                                              |
| `net.js`      | Fetches a file with progress, and turns a failed fetch into a sentence for the reader.                                                       |
| `progress.js` | The loading bar at the top of the page.                                                                                                      |
| `access.js`   | The time left to read the data on Buildkite's artifact host, and the button that opens the page again through Buildkite, with the view kept. |
| `store.js`    | The data of the viewer directory: the manifests, the selected baseline, and the arrays, fetched when a view needs them and kept.             |
| `state.js`    | The store and the choices of the reader, such as the mode, the level, the time, the scales and the colors.                                   |
| `overview.js` | The header and the overview of the build.                                                                                                    |
| `sidebar.js`  | The list of simulations and the list of variables, with their searches.                                                                      |
| `variable.js` | The view of one variable: its comparison, its controls and its figures, and the probe of a point on a map.                                   |
| `app.js`      | Starts the page and shows the view that the address names.                                                                                   |

The address of the page names the view: `#` the overview, `#<simulation>` a simulation, and
`#<simulation>/<variable>` a variable.
A change of the address redraws the view, so the browser's back button and a copied link work.
A view that a newer view replaced can still be loading; it draws nothing once it is no longer on
screen.

Every figure function takes its options as its last argument, and no module of the first table
keeps state between calls.
The options are the theme, the scales of values and of heights, the colormaps and bounds, and the
grid and coastlines of maps.
`figureOpts` of `state.js` builds them from the choices of the reader.
The same variable with the same options therefore gives the same figure, whatever was drawn
before.

The page fetches the description of a simulation when it opens the simulation.
It fetches each variable with an HTTP range request for its span of the blob, and the maps of
one time with one more request.
The store keeps every variable it fetched and keeps maps up to 256 MB, dropping the maps used
longest ago first.
After a map is drawn, the store fetches the maps of the next and of the previous time.
Each range answer reports the size of the whole blob, and the store compares it with the size in
the description.
A difference means that the directory was packed again while the page was open, and the page then
asks the reader to reload it rather than read values at the wrong offsets.

## Tests

| Command                                           | What it checks                                                                                                                                                                                                                                                                                                                                                                                                       |
|:------------------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `julia --project=test test/runtests.jl`           | The kernels, the blob, the reduction of a synthetic simulation, the checks, the comparison, a difference below single precision, the removal of identical baselines, a viewer written from broken and missing output, and the choice of the reference of `main` in a store in the layout of the reproducibility tests. It writes `test/fixture/`, a viewer directory of a synthetic simulation, for the other tests. |
| `node --test test/site.test.mjs`                  | That the page reads the values that Julia wrote at the same indices, and that every figure of every variable of a packed build is well formed, on linear and logarithmic scales.                                                                                                                                                                                                                                     |
| `CHROME=<chromium> node --test test/page.e2e.mjs` | The page in a headless Chromium: the overview, one variable of each kind, the modes, the logarithmic scale, a point selected on a map, a change of variable while a point loads on a slow network, the searches and the theme, with no error reported by the page.                                                                                                                                                   |
| `bash test/ci/rehearse.sh STORE ATMOS OUT`        | The CI step, `ci/output_viewer.sh`, with a stand-in for `buildkite-agent`, on the artifacts under `STORE`.                                                                                                                                                                                                                                                                                                           |

The node tests need Node 22 or later, and read the viewer directory at `$VIEWER_OUTPUT`, such as
one that `bin/pack.jl` writes, or the fixture where it is not set.
`test/page.e2e.mjs` takes the path of a Chromium binary, such as the `chrome-headless-shell` that
Playwright installs, and writes screenshots to `$SHOTS` when it is set.
The fixture is too small for a view to be replaced while it loads, so the check of that case
needs a packed build of a real simulation.
`test/Project.toml` is the environment of the Julia tests, lighter than the `.buildkite` environment
of ClimaAtmos and with its compat bounds.
The test of the reference store reads `reproducibility_tests/reproducibility_utils.jl` of the
ClimaAtmos checkout that holds this directory, or of the checkout at `$CLIMAATMOS`.
`.github/workflows/output_viewer.yml` runs the three test files in that environment when a file of
the viewer or `reproducibility_utils.jl` changes.
