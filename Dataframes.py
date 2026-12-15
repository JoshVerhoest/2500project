# Builds cleaned_hits.csv from the raw full_league_hits.csv.
# Keeps only the model columns, adds a spray angle and a hit/out label, and drops incomplete rows.

import pandas as pd
import numpy as np



# Load only the columns the models need (plus "events", used to build the label)
main_df = pd.read_csv("full_league_hits.csv", usecols=[
    "launch_speed",
    "launch_angle",
    "bat_speed",
    "swing_length",
    "attack_angle",
    "attack_direction",
    "swing_path_tilt",
    "intercept_ball_minus_batter_pos_x_inches",
    "intercept_ball_minus_batter_pos_y_inches",
    "hc_x",
    "hc_y",
    "events"
])

# Spray angle: horizontal direction of the batted ball, measured from home plate.
# (125.42, 198.27) is home plate's position in the hit-coordinate system.
# The 0.75 factor is a scaling applied to the angle.
main_df["spray_angle"] = np.degrees(np.arctan((main_df["hc_x"] - 125.42) / (198.27 - main_df["hc_y"]))) * .75

# Target label: 1 if the play was a hit (single/double/triple/home run), otherwise 0
main_df['hit'] = main_df['events'].isin(['single', 'double', 'triple', 'home_run']).astype(int)

# "events" was only needed to make the label, so drop it, then remove rows with any missing value
main_df = main_df.drop(columns=['events'])
main_df = main_df.dropna(axis=0)

# Save the cleaned data for the models to read
main_df.to_csv("cleaned_hits.csv", index=False)

# Sanity check: print the fraction of rows that are hits
print((main_df['hit'] == 1).sum() / len(main_df['hit']))
