# Archived GRT feeds

A fixed copy of the two Grand River Transit GTFS feeds, so that the station
audit in CI does not depend on the Region of Waterloo's server or change when a
feed is republished. Downloaded 2026-12-27.

Source: [GRT open data](https://www.grt.ca/about-grt/open-data/). Contains
information provided by the Regional Municipality of Waterloo under its open
data licence.

## Updating

Replace the copies, then check that the audit still passes:

```bash
curl -fL -o testdata/grt/staticfeeds-1.zip https://webapps.regionofwaterloo.ca/api/grt-routes/api/staticfeeds/1
curl -fL -o testdata/grt/staticfeeds-2.zip https://webapps.regionofwaterloo.ca/api/grt-routes/api/staticfeeds/2
jarrett --audit-stations --feeds testdata/grt/staticfeeds-*.zip
```

The new feeds must cover `service_date` in `jarrett.toml`. Update the download
date above too.
