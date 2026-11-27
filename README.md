# Can you spot a hazardous asteroid without the two numbers that define one?

NASA flags an asteroid as "potentially hazardous" using a simple rule on two numbers:
its orbit comes within 0.05 au of Earth's orbit (MOID ≤ 0.05) and it is big enough
(absolute magnitude H ≤ 22). This project trains two models on about 6,000 near-Earth
asteroids:

- **Model A** tries to predict the label *without* MOID, H or diameter, using only close-approach and orbit-shape features.
- **Model B** is given only MOID and H, to check that a tiny decision tree rediscovers NASA's rule.

**Result:** Model B recovers the rule almost exactly (precision 0.995, recall 0.977).
Model A, without the defining features, finds about two thirds of hazardous asteroids
(recall 0.68) and is right a little over half the time when it flags one (precision 0.57).

## Run it

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
$env:NASA_API_KEY = "<your key>"          # only needed for the first download
.\venv\Scripts\python.exe fetch_data.py   # ~6 minutes the first time, instant afterwards
.\venv\Scripts\python.exe train_models.py
```

The API key is read from the `NASA_API_KEY` environment variable and is never written to
any file or printed.

## Dashboard

A Streamlit dashboard shows the results and lets you try the models on your own values:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

It opens at http://localhost:8501 with five pages: Overview, Asteroid Prediction, Model
Comparison, Data Visualization and Dataset Explorer.

The dashboard never retrains and never calls the NASA API. `train_models.py` saves both
fitted models and their test scores to `models/`, and the dashboard loads those files. If
you rebuild `asteroids.csv`, run `train_models.py` again so the saved models match it.

## Data

`fetch_data.py` downloads pages 0–299 of the NASA NeoWs browse endpoint
(`https://api.nasa.gov/neo/rest/v1/neo/browse`, `size=20`), sleeping 1 second between
requests and retrying failures with backoff. Each page is saved to `cache/page_NNN.json`,
so reruns make no API calls. It then writes `asteroids.csv` with one row per asteroid
(6,000 rows):

| Column | Source |
|---|---|
| `id`, `name` | top level |
| `absolute_magnitude_h` | top level |
| `diameter_km_min`, `diameter_km_max` | `estimated_diameter.kilometers` |
| `closest_miss_distance_au` | smallest `miss_distance.astronomical` over the asteroid's Earth close approaches |
| `fastest_relative_velocity_km_s` | largest `relative_velocity.kilometers_per_second` over the same approaches |
| `minimum_orbit_intersection` (MOID), `eccentricity`, `inclination`, `semi_major_axis`, `perihelion_distance`, `aphelion_distance`, `orbital_period` | `orbital_data` |
| `is_potentially_hazardous` | `is_potentially_hazardous_asteroid` (the label) |

Two things to know about the data:

- **Only Earth approaches are used.** `close_approach_data` also lists passes of Venus,
  Mars, Mercury, Jupiter and the Moon. Those are ignored, since the label is about Earth.
- **925 asteroids have no Earth approach on record** (324 have no approaches at all, 601
  only pass other bodies). Their two close-approach columns are empty in the CSV, and both
  models are trained and tested on the remaining 5,075. Only 1.8% of the dropped
  asteroids are hazardous, so the modelling set is slightly richer in hazardous
  asteroids (21.7%) than the full download (18.6%).

The browse endpoint returns asteroids in catalogue order, so this is the first 6,000
catalogued near-Earth objects, not a random sample. Early discoveries skew large and
bright, which is why the hazardous share here is much higher than in the full catalogue.

## Models

Both models use the same stratified 80/20 split (4,060 train, 1,015 test,
`random_state=42`), so they are scored on the same 1,015 asteroids.

**Class balance** (5,075 asteroids): 3,976 not hazardous (78.3%), 1,099 hazardous (21.7%).

### Model A: random forest without the defining features

`RandomForestClassifier(n_estimators=300, class_weight="balanced")` on eight features:
closest miss distance, fastest relative velocity, eccentricity, inclination, semi-major
axis, perihelion distance, aphelion distance and orbital period. MOID, H and diameter are
excluded.

| Test set, hazardous class | |
|---|---|
| Precision | 0.568 |
| Recall | 0.682 |

| | Predicted safe | Predicted hazardous |
|---|---|---|
| **Actually safe** | 681 | 114 |
| **Actually hazardous** | 70 | 150 |

Closest miss distance is the most important feature (0.27), followed by perihelion
distance (0.18) and fastest relative velocity (0.14). That makes sense: an asteroid can
never pass closer than its MOID, so a small recorded miss distance is evidence of a small
MOID. The model's ceiling is low for a structural reason, though. Half of the label is
size (H), and nothing in Model A's features says how big the asteroid is, so it cannot
tell a small close-passing rock from a large one.

![Feature importance for Model A](feature_importance.png)

### Model B: depth-2 decision tree on MOID and H

`DecisionTreeClassifier(max_depth=2)` on MOID and H only.

| Test set, hazardous class | |
|---|---|
| Precision | 0.995 |
| Recall | 0.977 |

| | Predicted safe | Predicted hazardous |
|---|---|---|
| **Actually safe** | 794 | 1 |
| **Actually hazardous** | 5 | 215 |

The learned splits land on NASA's rule:

```
|--- minimum_orbit_intersection <= 0.0499
|   |--- absolute_magnitude_h <= 22.0350
|   |   |--- class: True
|   |--- absolute_magnitude_h >  22.0350
|   |   |--- class: False
|--- minimum_orbit_intersection >  0.0499
|   |--- class: False
```

The few errors are not really the tree's fault. Across all 6,000 asteroids, 18 labels
disagree with the rule "MOID ≤ 0.05 and H ≤ 22" applied to the values in the download: 17
are flagged hazardous with H between 22.01 and 22.57, and one (2006 QJ65, H = 22.00) is
not flagged. A likely explanation is that H estimates get revised and the flag and the
H value in the API are not always from the same revision, but this was not verified.

![MOID vs H, colored by hazardous label](moid_vs_h.png)

## Files

| File | What it is |
|---|---|
| `fetch_data.py` | Downloads and caches the API pages, builds `asteroids.csv` |
| `train_models.py` | Prints class balance and metrics, trains both models, saves the plots and the models |
| `asteroids.csv` | One row per asteroid |
| `cache/` | Raw API pages |
| `moid_vs_h.png`, `feature_importance.png` | Plots |
| `models/` | Fitted models (`.joblib`) and `metrics.json`, written by `train_models.py` |
| `app.py` | Dashboard entry point |
| `pages/` | One file per dashboard page |
| `utils/` | Data loading, model loading and prediction, charts, page layout |
| `assets/style.css`, `.streamlit/config.toml` | Dashboard styling and theme |
| `requirements.txt` | Python dependencies |
