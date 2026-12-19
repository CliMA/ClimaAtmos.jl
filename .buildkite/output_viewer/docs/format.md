# Format of a viewer directory

A viewer directory holds the page and the reduced output of one build, compared with one or more
baselines.
`src/Viewer.jl` writes it, and the page reads it by relative address from the server that serves
it.
The manifests and the descriptions of the simulations have `"version": 1`.

| Path                                  | Content                                                                                  |
|:------------------------------------- |:---------------------------------------------------------------------------------------- |
| `index.html`, `viewer.css`, `js/*.js` | the page, copied from `site/`                                                            |
| `manifest.json`                       | the build, its jobs, its simulations, and its baselines                                  |
| `data/<key>.json`                     | the description of each variable of simulation `<key>`                                   |
| `data/<key>.bin`                      | the arrays of simulation `<key>`                                                         |
| `baseline/`, `previous/`              | the same simulations of each baseline, with a `manifest.json` and a `data/` of their own |

## manifest.json

| Field       | Content                                                                                                                                                                                                                                     |
|:----------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pipeline`  | `org`, `slug` and `repo` (the GitHub repository)                                                                                                                                                                                            |
| `build`     | `number`, `url`, `state`, `branch`, `commit`, `message`, `pr` and `pr_url`                                                                                                                                                                  |
| `jobs`      | one entry per job of the build: `id`, `label`, `state`, `url`, `run_s` (the run time in seconds), `runs` (the keys of the simulations that the job wrote), and `links` (the other artifacts of the job, each with `path`, `size` and `url`) |
| `runs`      | one entry per simulation, described in the section on run entries                                                                                                                                                                           |
| `baselines` | one entry per baseline: `key` (`main` or `previous`), `label`, `number` (the build, or null for the reference store) and `path` (`baseline/` or `previous/`)                                                                                |
| `notes`     | sentences on what is missing, such as a baseline that could not be read; the overview shows them                                                                                                                                            |
| `self_url`  | the address of the page on the artifact host, or null; the Copy link button uses it                                                                                                                                                         |
| `generated` | the time of writing, in UTC                                                                                                                                                                                                                 |

The manifest of a baseline has the same fields, with `baselines` and `notes` empty and `self_url`
null, except that the `build` of the reference of `main` from the reproducibility store has only
`number`, which is null, and `commit`.

### Run entries

| Field       | Content                                                                                                                                                                                                         |
|:----------- |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `key`       | the name of the simulation, the directory of its output in the artifacts                                                                                                                                        |
| `data`      | the path of its description, `data/<key>.json`                                                                                                                                                                  |
| `job_id`    | the job that wrote it                                                                                                                                                                                           |
| `bytes`     | the size of its description and blob                                                                                                                                                                            |
| `skipped`   | the number of files and variables left out                                                                                                                                                                      |
| `variables` | one entry per variable: `id`, `short_name`, `dims`, `crc32c`, `nonfinite`, `violations`, and `diff`, which holds for each baseline key `identical`, `comparable`, `rel`, `nonfinite_base` and `violations_base` |

A simulation whose output could not be read has no variables and a nonzero `skipped`.

## data/<key>.json

| Field        | Content                                                     |
|:------------ |:----------------------------------------------------------- |
| `key`        | the name of the simulation                                  |
| `blob`       | the file name of the blob, `<key>.bin`                      |
| `blob_bytes` | the size of the blob in bytes                               |
| `skipped`    | one sentence per file or variable left out, with the reason |
| `variables`  | the descriptions of the variables                           |

A variable description has these fields.

| Field                                      | Content                                                                                                                                    |
|:------------------------------------------ |:------------------------------------------------------------------------------------------------------------------------------------------ |
| `id`                                       | the name of its file without `.nc`, such as `ta_1h_average`, followed by `/<variable>` when the file holds more than one variable          |
| `name`, `short_name`, `long_name`, `units` | from the NetCDF file                                                                                                                       |
| `reduction`, `period`                      | from the file name, such as `average` and `1h`                                                                                             |
| `dims`, `size`                             | the dimensions and the size of the full field                                                                                              |
| `stats`                                    | `min`, `max`, `mean` and `count` over the finite values of the full field                                                                  |
| `crc32c`                                   | the CRC32C checksum of the bytes of the full field, in the type that the NetCDF file stores                                                |
| `checks`                                   | `nonfinite`, the number of non-finite values, and for a quantity with physical bounds `bounds`: `lower`, `upper`, `violations` and `worst` |
| `coords`                                   | a reference into the blob for each coordinate, with `units` and, for time, `since`                                                         |
| `products`                                 | the reduced arrays, described in the section on products                                                                                   |
| `span`                                     | the bytes `[start, end)` of the blob that hold the coordinates and the products except the maps                                            |
| `diff`                                     | for each baseline key, the comparison described in the section on comparisons                                                              |

A reference into the blob has `offset` in bytes, `length` in values, `shape`, and `dtype`, `f32` or
`f64`.
In a baseline, a variable identical to the build's, by checksum and by its coordinates byte for
byte, has `same_as_build: true` and no `coords`, `products` or `span`; the page uses the build's
arrays for it.

### Products

Each product has `dims` and `array`, a reference into the blob.
Which products a variable has depends on its dimensions.

| Product   | Variable                                  | Content                                                                                                                     |
|:--------- |:----------------------------------------- |:--------------------------------------------------------------------------------------------------------------------------- |
| `series`  | every variable on a grid or a column      | the area-weighted horizontal mean against time, at each height where there is height; for a single column, the field itself |
| `columns` | output at a list of columns               | the field at every column                                                                                                   |
| `zonal`   | a field on longitude, latitude and height | the mean over longitude, against latitude and height                                                                        |
| `section` | a field with one horizontal dimension     | the field itself                                                                                                            |
| `maps`    | a field on two horizontal dimensions      | the field at every level, at a subset of the times                                                                          |

A `columns`, `zonal` or `section` product longer than 120000 values keeps a subset of the times,
always with the last, and lists the times it keeps in `time_index`, which counts from 0.
For the maps the limit is 2000000 values; the `series` keeps every time.
`z_index` lists the levels of `maps`, and `level_range` the range of each level over all times,
which sets the colors of a map.

## Blob

The blob holds the arrays as little-endian `Float32` or `Float64` in column-major order, each at an
offset that is a multiple of 8.
The arrays of one variable are contiguous, in the order coordinates, products, maps.
The maps of all levels at one time are contiguous, so the page fetches the maps of one time with
one range request.

## Checks

A value violates the bounds of its quantity when it lies outside them by more than a tolerance.
The tolerance is 1e-6 of the scale of the field, the largest magnitude among the field and its
bounds, and at least 1.2e-38, the smallest normal `Float32`.
Single-precision output has a relative rounding error of 1.2e-7 per operation, so an average of
values at a bound can lie a few units in the last place beyond it, as cloud fractions of
100.000015 % do; the tolerance leaves such values out.
A field of values near zero has a scale too small to cover the subnormal numbers that its
arithmetic leaves, which the least value of the tolerance leaves out.
`src/Reduce.jl` lists the bounds by short name: mass fractions, water paths, the turbulent kinetic
energy, the mixing length, diffusivities, the relative humidity, the density, the pressure and the
temperatures are not negative, and the cloud fractions and the area fraction stay within their
range.

## Comparisons

`diff.<baseline>` of a variable compares the product of the variable that holds the most of its
field, in the order maps, section, columns, series, with the same product of the baseline.
A variable whose checksums differ while that product agrees has `rel` 0; the page then says that
the difference is not in the plotted values.

| Field                               | Content                                                                         |
|:----------------------------------- |:------------------------------------------------------------------------------- |
| `identical`                         | whether the checksums of the full fields agree                                  |
| `comparable`                        | whether the products sample the same points; if not, `why` says how they differ |
| `product`                           | the product compared                                                            |
| `maxabs`, `rms`                     | the largest and the root mean square difference, in the units of the variable   |
| `rel`                               | the largest difference divided by the range of the product over both builds     |
| `count`                             | the number of points where both builds are finite                               |
| `nonfinite_base`, `violations_base` | the checks of the baseline variable                                             |
