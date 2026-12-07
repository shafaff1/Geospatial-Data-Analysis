
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------
# 1. PROJECT SETUP
# ---------------------------------------

np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "datasets"
OUTPUT_DIR = BASE_DIR / "outputs"
VISUAL_DIR = BASE_DIR / "visualizations"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
VISUAL_DIR.mkdir(exist_ok=True)

print("GEOSPATIAL DATA ANALYSIS")
print("=" * 45)

# ---------------------------------------
# 2. CITY COORDINATES
# ---------------------------------------

city_centers = {
    "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558),
    "Madurai": (9.9252, 78.1198),
    "Nagercoil": (8.1833, 77.4119),
    "Kochi": (9.9312, 76.2673),
    "Bengaluru": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Kolkata": (22.5726, 88.3639)
}

city_states = {
    "Chennai": "Tamil Nadu",
    "Coimbatore": "Tamil Nadu",
    "Madurai": "Tamil Nadu",
    "Nagercoil": "Tamil Nadu",
    "Kochi": "Kerala",
    "Bengaluru": "Karnataka",
    "Hyderabad": "Telangana",
    "Mumbai": "Maharashtra",
    "Delhi": "Delhi",
    "Kolkata": "West Bengal"
}

# ---------------------------------------
# 3. GENERATE SAMPLE GEO DATA
# ---------------------------------------

number_of_records = 300

selected_cities = np.random.choice(
    list(city_centers.keys()),
    number_of_records
)

latitudes = []
longitudes = []

for city in selected_cities:
    center_lat, center_lon = city_centers[city]

    latitudes.append(
        center_lat + np.random.normal(0, 0.035)
    )

    longitudes.append(
        center_lon + np.random.normal(0, 0.035)
    )

data = pd.DataFrame({
    "location_id": range(1001, 1001 + number_of_records),
    "city": selected_cities,
    "state": [city_states[city] for city in selected_cities],
    "latitude": latitudes,
    "longitude": longitudes,
    "customer_visits": np.random.randint(1, 30, number_of_records),
    "orders": np.random.randint(1, 15, number_of_records),
    "average_order_value": np.random.randint(200, 2000, number_of_records)
})

data["revenue"] = (
    data["orders"] * data["average_order_value"]
)

# Save original dataset
data.to_csv(
    DATA_DIR / "geospatial_customer_data.csv",
    index=False
)

print("Sample geographic dataset generated.")

# ---------------------------------------
# 4. DATA CLEANING AND VALIDATION
# ---------------------------------------

data.drop_duplicates(
    subset=["location_id"],
    inplace=True
)

data.dropna(inplace=True)

data = data[
    data["latitude"].between(-90, 90) &
    data["longitude"].between(-180, 180)
].copy()

data["city"] = data["city"].str.strip().str.title()
data["state"] = data["state"].str.strip().str.title()

# ---------------------------------------
# 5. HAVERSINE DISTANCE CALCULATION
# ---------------------------------------

def haversine_distance(lat1, lon1, lat2, lon2):
    earth_radius = 6371

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    c = 2 * np.arcsin(np.sqrt(a))

    return earth_radius * c


data["distance_from_city_center_km"] = [
    haversine_distance(
        row.latitude,
        row.longitude,
        city_centers[row.city][0],
        city_centers[row.city][1]
    )
    for row in data.itertuples()
]

# Save cleaned data
data.to_csv(
    OUTPUT_DIR / "cleaned_geospatial_data.csv",
    index=False
)

# ---------------------------------------
# 6. CITY-WISE ANALYSIS
# ---------------------------------------

city_analysis = data.groupby("city").agg(
    total_customers=("location_id", "count"),
    total_visits=("customer_visits", "sum"),
    total_orders=("orders", "sum"),
    total_revenue=("revenue", "sum"),
    average_distance_km=(
        "distance_from_city_center_km", "mean"
    )
).reset_index()

city_analysis = city_analysis.sort_values(
    by="total_customers",
    ascending=False
)

city_analysis.to_csv(
    OUTPUT_DIR / "city_wise_analysis.csv",
    index=False
)

# ---------------------------------------
# 7. STATE-WISE ANALYSIS
# ---------------------------------------

state_analysis = data.groupby("state").agg(
    total_customers=("location_id", "count"),
    total_orders=("orders", "sum"),
    total_revenue=("revenue", "sum")
).reset_index()

state_analysis = state_analysis.sort_values(
    by="total_customers",
    ascending=False
)

state_analysis.to_csv(
    OUTPUT_DIR / "state_wise_analysis.csv",
    index=False
)

# ---------------------------------------
# 8. OVERALL STATISTICS
# ---------------------------------------

total_locations = len(data)
total_cities = data["city"].nunique()
total_states = data["state"].nunique()
total_orders = data["orders"].sum()
total_revenue = data["revenue"].sum()

average_distance = (
    data["distance_from_city_center_km"].mean()
)

top_city = city_analysis.iloc[0]["city"]
top_state = state_analysis.iloc[0]["state"]

# ---------------------------------------
# 9. GENERATE REPORT
# ---------------------------------------

report = f"""
GEOSPATIAL DATA ANALYSIS REPORT
========================================

DATASET INFORMATION
----------------------------------------
Total Location Records: {total_locations}
Total Cities: {total_cities}
Total States: {total_states}

GEOGRAPHIC ANALYSIS
----------------------------------------
Average Distance from City Centre:
{average_distance:.2f} km

BUSINESS ANALYSIS
----------------------------------------
Total Orders: {total_orders}
Total Revenue: Rs. {total_revenue:,.2f}

TOP PERFORMING LOCATIONS
----------------------------------------
City with Most Location Records: {top_city}
State with Most Location Records: {top_state}

CONCLUSION
----------------------------------------
The analysis explores geographic customer distribution,
city-wise activity, state-wise performance, orders,
revenue, and distance from city centres.

These findings can help businesses understand regional
customer activity and identify areas for further analysis.

DATASET NOTE
----------------------------------------
This project uses synthetically generated geographic
sample data for educational and demonstration purposes.
It does not contain actual customer location records.
"""

with open(
    OUTPUT_DIR / "geospatial_analysis_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

# ---------------------------------------
# 10. VISUALIZATION: CUSTOMER LOCATIONS
# ---------------------------------------

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    data["longitude"],
    data["latitude"],
    c=data["revenue"],
    cmap="viridis",
    alpha=0.7,
    s=35
)

plt.colorbar(scatter, label="Revenue (Rs.)")

for city, (lat, lon) in city_centers.items():
    plt.scatter(lon, lat, marker="x", color="red", s=70)
    plt.annotate(
        city,
        (lon, lat),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8
    )

plt.title("Geographic Distribution of Customer Locations")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    VISUAL_DIR / "customer_location_map.png"
)
plt.close()

# ---------------------------------------
# 11. VISUALIZATION: CITY-WISE CUSTOMERS
# ---------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    city_analysis["city"],
    city_analysis["total_customers"]
)

plt.title("Customer Distribution by City")
plt.xlabel("City")
plt.ylabel("Number of Customer Records")
plt.xticks(rotation=35)
plt.tight_layout()

plt.savefig(
    VISUAL_DIR / "city_wise_customers.png"
)
plt.close()

# ---------------------------------------
# 12. VISUALIZATION: STATE-WISE REVENUE
# ---------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    state_analysis["state"],
    state_analysis["total_revenue"]
)

plt.title("Revenue Distribution by State")
plt.xlabel("State")
plt.ylabel("Revenue (Rs.)")
plt.xticks(rotation=35)
plt.tight_layout()

plt.savefig(
    VISUAL_DIR / "state_wise_revenue.png"
)
plt.close()

# ---------------------------------------
# 13. VISUALIZATION: DISTANCE DISTRIBUTION
# ---------------------------------------

plt.figure(figsize=(9, 6))

plt.hist(
    data["distance_from_city_center_km"],
    bins=20,
    edgecolor="black"
)

plt.title("Customer Distance from City Centres")
plt.xlabel("Distance (km)")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    VISUAL_DIR / "distance_distribution.png"
)
plt.close()

# ---------------------------------------
# 14. DISPLAY FINAL RESULTS
# ---------------------------------------

print("\nOVERALL RESULTS")
print("-" * 45)
print("Total Location Records:", total_locations)
print("Total Cities:", total_cities)
print("Total States:", total_states)
print("Total Orders:", total_orders)
print("Total Revenue: Rs.", round(total_revenue, 2))
print("Average Distance:", round(average_distance, 2), "km")

print("\nCITY-WISE ANALYSIS")
print(city_analysis.round(2).to_string(index=False))

print("\nSTATE-WISE ANALYSIS")
print(state_analysis.round(2).to_string(index=False))

print("\nProject completed successfully!")
print("Check datasets, outputs and visualizations folders.")
