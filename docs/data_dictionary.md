# Source columns and availability

One `hour.csv` row is one system-wide hourly observation. Timestamps are source-local,
timezone-naive labels formed from `dteday` and `hr`. The assignment assumes each
count/weather observation becomes available immediately after its hour ends.
Duplicate timestamps are audited, not reinterpreted as distinct daylight-saving hours.

| Column | Meaning | Forecast use |
|---|---|---|
| `instant` | Source row identifier | Excluded |
| `dteday` | Date, YYYY-MM-DD | Constructs timestamp/calendar |
| `season` | Archive labels: 1 spring, 2 summer, 3 autumn, 4 winter | Excluded |
| `yr` | 0 = 2011, 1 = 2012 | Excluded |
| `mnth` | Month, 1–12 | Derived from target timestamp; categorical |
| `hr` | Start hour, 0–23 | Target-hour category |
| `holiday` | Holiday indicator, 0/1 | Known target calendar field |
| `weekday` | Sunday = 0 through Saturday = 6 | Reconstructed in this convention |
| `workingday` | 1 if neither weekend nor holiday | Known target calendar field |
| `weathersit` | 1 clear; 2 mist/cloud; 3 light precipitation; 4 severe precipitation/fog | Excluded |
| `temp` | Normalized temperature in supplied units | At t−1 only |
| `atemp` | Normalized apparent temperature | Excluded |
| `hum` | Normalized relative humidity, percent divided by 100 | At t−1 only |
| `windspeed` | Normalized wind speed, divided by 67 | At t−1 only |
| `casual` | Casual-user rentals | Excluded: outcome component |
| `registered` | Registered-user rentals | Excluded: outcome component |
| `cnt` | Total rentals, casual + registered | Training outcome; history at t−1, t−24, t−168 and complete t−24…t−1 mean |

The archive and current UCI page describe temperature normalization differently;
this project retains the supplied normalized numbers and never converts them to
degrees. Source labels outside the required inputs do not influence forecasts.

A missing timestamp has no recorded target. A recorded zero stays an observation.
Missing historical inputs have explicit flags and training-median replacements;
missing target counts are never manufactured.
