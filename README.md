# Bolt Case Study: Ride Hailing Demand Prediction

> **Passed.** This solution passed the case study round of Bolt's Data Scientist interview process.

**Company:** Bolt · **Role:** Data Scientist · **Stage:** Home task (1 week) · **When:** Aug to Sep 2024

**Notebook:** [`Ride Hailing Prediction.ipynb`](Ride%20Hailing%20Prediction.ipynb)

## The problem

Ride hailing is a two sided marketplace: riders want a car quickly, drivers want as little idle time as possible. The task was to explore a month of ride data from Tallinn and build a model that **guides drivers towards areas with higher expected demand at a given time and location**, and then to discuss how such a model would be deployed, communicated to drivers, and validated in live operations.

## The data

A synthetic dataset of ~627,000 rides in Tallinn for March 2022 (`robotex5.csv`), one row per ride:

| Column | Description |
|---|---|
| `start_time` | Timestamp of the ride order |
| `start_lat`, `start_lng` | Pickup coordinates |
| `end_lat`, `end_lng` | Drop off coordinates |
| `ride_value` | Monetary value of the ride |

The dataset is not included in this repository. To run the notebook, place `robotex5.csv` next to it.

## Approach

The solution has four parts: clean the data, turn the map into regions, forecast demand per region and hour, and convert the forecast into a recommendation for an individual driver.

### 1. Exploration, feature engineering and outlier removal

- Parsed timestamps into `hour`, `day`, `weekday`, `is_weekend` and `week_of_month`.
- Computed the **haversine distance** between pickup and drop off. Some drop offs were on other continents (trip lengths up to ~15,000 km), so I used an **Isolation Forest** on distance with a deliberately low contamination (0.1%) to drop only the clear anomalies. This removed 619 of 627,210 rides and brought the maximum trip length down to ~95 km.

![Distance outliers](images/distance_outliers.png)

- Demand has a clear weekly shape. Weekdays peak in the evening; weekends peak at night (21:00 to 00:00). Weekday mornings (09:00 to 12:00) are busier than weekend mornings because of commuting. This is why `is_weekend` is a model feature.

![Demand by weekday and time of day](images/demand_by_weekday_and_time.png)

### 2. Turning the city into regions with KMeans

Pickup coordinates were clustered with KMeans so that demand can be forecast per region rather than per coordinate.

- **Time based split:** the first three weeks (days 1 to 21) are the training set and the last week is the test set, so the clustering and the regression are both evaluated on a future period.
- **Choosing k:** I looked at the elbow curve (WCSS) and the silhouette score together for k = 6…25, and chose **k = 19**: it has one of the highest silhouette scores and gives regions small enough to be actionable for a driver.

![Elbow and silhouette](images/elbow_silhouette.png)

![KMeans clusters on train and test](images/kmeans_clusters_train_test.png)

Looking at a single hour (17 March, 15:00) on the map shows something worth knowing before recommending anything: the city centre has by far the most rides, but one of the **lowest average ride values**. Demand count and revenue are not the same objective.

![Clusters for one example hour](images/cluster_map_example_hour.png)

### 3. Forecasting demand per region and hour

Rides were aggregated to `(cluster, weekday, hour, week_of_month)` and the ride count became the target.

- **Features:** cluster and weekday (one hot), `is_weekend`, and the hour encoded as `sin`/`cos` so that 23:00 and 00:00 are neighbours.
- **Models:** Random Forest, Gradient Boosting and Linear Regression, each tuned with `GridSearchCV`.

Results on the held out last week:

| Model | MSE | R² |
|---|---|---|
| **Random Forest** | **401.2** | **0.898** |
| Gradient Boosting | 406.2 | 0.897 |
| Linear Regression | 1143.5 | 0.709 |

Random Forest was selected. Its most important features are the city centre cluster and the hour encoding.

### 4. From forecast to a recommendation for one driver

A script simulates the live use case: given a driver's location and the current time, it

1. predicts demand for all 19 regions for that hour,
2. computes the haversine distance from the driver to each region centre,
3. scores each region as `demand × 0.9^distance_km`, so far away regions are discounted,
4. normalises the scores into probabilities and **samples** the suggested region from them.

Sampling instead of always returning the top region is deliberate. If every idle driver is sent to the single best region, supply overshoots there and the recommendation destroys the opportunity it points at. Sampling proportionally to the score spreads drivers across regions in line with expected demand.

Example output for a driver at (59.4557, 24.6496) on a Sunday at 02:00:

```
Current Cluster: 5
You are suggested to drive to the cluster 18, with predicted demand 246.7 and score 0.51 out of 1
```

![Predicted demand at cluster centres](images/predicted_demand_map.png)

## Deployment, communication and validation

- **Serving:** the model can be containerised and exposed behind a REST API that the driver app calls with location and time; MLflow tracks model versions and performance over time.
- **Communicating to drivers:** push notifications with the suggested area, sent early enough that drivers can plan their repositioning.
- **Validating in production:** an A/B test comparing the recommendations against the current system, measured on overall demand coverage and customer satisfaction.

## What I would add next

- **The supply side.** The model only sees demand. Knowing how many drivers are already in or heading to a region is needed to match supply to demand dynamically.
- **Richer features:** weather, public holidays, public transport disruptions, and seasonality (which needs more than one month of data).
- **Road distance and traffic** instead of straight line haversine distance.
- **Ride value**, not just ride count, in the scoring. The cluster map above shows they can point in different directions.

## Tech stack

Python · pandas · NumPy · sklearn (KMeans, Isolation Forest, Random Forest, Gradient Boosting, GridSearchCV) · SciPy · seaborn / matplotlib · staticmap

## More case studies

Each of these also passed the case study round of the interview process it was written for.

- [US Census income prediction](https://github.com/berkekavak/CensusIncomePrediction) (Dataiku): imbalanced classification with a stakeholder presentation
- [Mobile game analytics](https://github.com/berkekavak/MobileGameAnalytics) (Dream Games): KPIs in SQL, an A/B test and purchase prediction
- [Sales probability of a loan request](https://github.com/berkekavak/LoanSalesProbability) (CHECK24): interpretable vs. black box classification
- [Entity name resolution](https://github.com/berkekavak/EntityNameResolution) (Alpas): fuzzy matching of company names
- [LLM extraction from patient interviews](https://github.com/berkekavak/PatientInterviewExtraction) (mama health): structured data from unstructured text, with evaluation

---

*Independent personal work, published as a portfolio piece. Not affiliated with or endorsed by Bolt. The company's dataset and assignment document are not included in this repository.*
