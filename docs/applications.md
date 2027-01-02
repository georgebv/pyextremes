# Applications

People use `pyextremes` in many fields, from coastal engineering to finance and
astronomy. This page lists some of this work as inspiration for your own analysis.

!!! note
    This work was done by its own authors and is not reviewed or endorsed by
    `pyextremes`. Methods and parameters which suit one dataset may not suit another.

## Tutorials and Talks

- [Extreme Value Theory: application to earthquake records in California](https://ssoudan.org/public/posts/2021-04-23-EVT-applications.html) -
  worked example which compares BM and POT estimates of earthquake magnitudes
- [Extreme value theory](https://www.albertomontanari.it/node/268) -
  lecture by Alberto Montanari with an example using daily rainfall in New York City
- [Extreme Value Analysis](https://www.youtube.com/watch?v=7XpZjt8cvgs) -
  introductory talk by Dimitry Venger at PyData Tel Aviv 2022 (video)

## Coasts and Oceans

- [Global dataset of storm surges and extreme sea levels for 1950–2024](https://doi.org/10.5194/essd-18-5759-2026) -
  GPD fits with confidence intervals for sea levels around the world
- [Extreme flood return levels in a U.S. mid-Atlantic estuary](https://doi.org/10.1038/s41597-025-05566-9) -
  return levels from 40 years of simulations, using both BM and POT
- [Wave climate around New Caledonia](https://doi.org/10.1007/s00382-024-07365-1) -
  extreme wave heights estimated using POT and GPD
- [Wave energy for offshore aquaculture in Peniche, Portugal](https://doi.org/10.3390/en18225934) -
  extreme waves which a wave energy converter has to survive

## Rivers and Rainfall

- [Validation of the SFINCS model on historical river floods](https://doi.org/10.5194/hess-30-5491-2026) -
  return periods of river discharge from annual maxima
- [Linking heavy rainfall to suspended sediment in an Alpine catchment](https://doi.org/10.5194/hess-30-2717-2026) -
  `get_extremes` used on its own to find independent sediment peaks
- [Extreme rainfall in the Bengawan Solo watershed, Java](https://doi.org/10.29244/j.agromet.38.1.36-48) -
  distributions fitted to daily rainfall from weather stations

## Finance and Insurance

- [Risk in the Russian economy](https://gssrr.org/JournalOfBasicAndApplied/article/view/17166) -
  large losses of the Moscow Exchange index compared with other stock markets
- [Mortality and extreme heat in France](https://doi.org/10.1017/s1748499526100335) -
  POT threshold selection for temperatures in Paris, as part of a climate stress test
- [Bitcoin liquidations on Hyperliquid](https://github.com/0xArchiveIO/examples/blob/main/pyextremes-declustering/declustering.ipynb) -
  notebook by 0xArchive which shows how the number of peaks in minute data depends on
  the [declustering](user-guide/4-peaks-over-threshold.md#declustering) distance `r`.
  The number of peaks alone does not show which `r` makes them independent.

## Space and Technology

- [Ground magnetometer observations at Valentia Observatory, Ireland](https://doi.org/10.1029/2023SW003565) -
  return levels of geomagnetic disturbances caused by space weather
- [Transient flares in quasar light curves](https://doi.org/10.48550/arXiv.2604.08196) -
  POT and GPD used to decide which changes in brightness are unusual
- [Anomaly detection in telecom performance indicators](https://doi.org/10.1109/comsnets59351.2024.10427016) -
  POT used to set thresholds for anomalies

## Software

- [metocean-stats](https://github.com/MET-OM/metocean-stats) -
  wind, wave, and ocean statistics by the Norwegian Meteorological Institute
- [resourcecode](https://github.com/Resourcecode-project/py-resourcecode) -
  access to and analysis of sea state hindcast data
- [PEACH](https://github.com/Ouranosinc/peach) -
  probabilistic analysis of climate hazards by Ouranos

## Share Your Work

If you used `pyextremes` in your work and would like to share it, you are very welcome
to do so - it may serve as inspiration for others! Papers, theses, notebooks, blog
posts, talks, and tools are all welcome, from any field and of any size.

- **Add it to this page** by
  [opening a pull request](https://github.com/georgebv/pyextremes/edit/master/docs/applications.md) -
  a link and one sentence about what you did is enough
- **Start a conversation** in
  [GitHub Discussions](https://github.com/georgebv/pyextremes/discussions) -
  show your results, ask for feedback, or find others working on similar problems

Work in progress is welcome too, and so are ideas for making `pyextremes` better.
