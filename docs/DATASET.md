# Dataset card: Building Data Genome Project 1 (BDG1)

* **Source**: https://github.com/buds-lab/the-building-data-genome-project (MIT licence).
* **Pinned to**: commit `521a6c0f0efe760a96dac656191ed7f4067c4b4d`. All 41 files used are listed
  with SHA-256 digests and sizes in `src/loadcast/data_manifest.json`; `loadcast fetch` refuses
  anything that does not match.
* **Citation**: Miller, C. and Meggers, F. (2017). The Building Data Genome Project: An open,
  public data set from non-residential building electrical meters. *Energy Procedia* 122, 439-444.
* **Content**: hourly whole-building electricity for 507 non-residential buildings (one usable year
  each, recorded between 2010 and 2015) plus weather from the nearest site station (temperature,
  humidity, dew point).

## What this project does with it

| Step | Rule |
|---|---|
| Quality filter | >= 8000 hourly readings; <= 2 % missing before repair; only gaps of up to 3 h are interpolated, any longer hole rejects the building; constant, non-positive or mostly-zero series rejected; weather sentinels (e.g. -9999) become missing and > 1 % missing temperature rejects |
| Result of the filter | **446 of 507** buildings pass |
| Evaluated sample | first **150** passing buildings in a seeded shuffle (seed 0) |
| Sample composition | Office 43, College Laboratory 33, Primary/Secondary Classroom 30, Dormitory 25, College Classroom 19 |
| Locations in the sample | New York 44, London 43, Phoenix 34, Chicago 21, Zurich 4, Los Angeles 3, Denver 1 (IANA timezone of the building) |

## Known issues

* One usable year per building, so test periods are largely a different season from training.
* Mostly US and UK academic and school buildings; not representative of industrial or residential
  load, and not of the last decade.
* Units are as published (hourly energy); no building-level metadata beyond usage and timezone is
  used.
