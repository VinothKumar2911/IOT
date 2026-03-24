import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

def main():
    directory = r"c:\Users\Asus\Documents\IOT dataset\New folder"

    files = [
        "Johnstone_river_coquette_point_joined.csv",
        "Water Quality Testing.csv",
        "Watera.csv",
        "brisbane_water_quality.csv",
        "water_potability.csv"
    ]

    dfs = []
    print("Reading CSV files...")
    for file in files:
        path = os.path.join(directory, file)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path, low_memory=False)
                # clean column names
                df.columns = [str(c).strip().lower() for c in df.columns]
                
                # Remove unnamed (entirely empty) columns
                df = df.loc[:, ~df.columns.str.contains('^unnamed')]
                
                # normalize common column names manually
                rename_dict = {}
                for col in df.columns:
                    if 'turbidity' in col: rename_dict[col] = 'turbidity'
                    elif 'ph' in col: rename_dict[col] = 'ph'
                    elif 'timestamp' in col: rename_dict[col] = 'timestamp'
                    elif 'conductivity' in col: rename_dict[col] = 'conductivity'
                    elif 'no3' in col: rename_dict[col] = 'no3'
                    elif 'temp' in col: rename_dict[col] = 'temp'
                
                df = df.rename(columns=rename_dict)
                dfs.append(df)
                print(f"Loaded: {file} with {len(df)} rows.")
            except Exception as e:
                print(f"Error loading {file}: {e}")

    if not dfs:
        print("No CSV files found. Exiting.")
        return

    print("Merging datasets...")
    merged_df = pd.concat(dfs, ignore_index=True)

    # Clean the data & drop columns completely NaNs
    merged_df = merged_df.dropna(how='all', axis=1)

    print("Parsing timestamps...")
    if 'timestamp' in merged_df.columns:
        # Coerce timestamp parsing, letting pandas infer the formats
        merged_df['timestamp'] = pd.to_datetime(merged_df['timestamp'], errors='coerce')
        # Sort chronologically to optimize for future predictions
        merged_df = merged_df.sort_values(by='timestamp').reset_index(drop=True)

    print("Interpolating missing values...")
    numeric_cols = merged_df.select_dtypes(include=[np.number]).columns
    
    # Fill NA using interpolation or mean fallback
    merged_df[numeric_cols] = merged_df[numeric_cols].interpolate(method='linear', limit_direction='both')
    merged_df[numeric_cols] = merged_df[numeric_cols].fillna(merged_df[numeric_cols].mean())

    print("Normalizing dataset...")
    scaler = MinMaxScaler()
    merged_df[numeric_cols] = scaler.fit_transform(merged_df[numeric_cols])

    output_path = os.path.join(directory, "merged_optimized_dataset.csv")
    print(f"Saving optimized dataset to {output_path}...")
    merged_df.to_csv(output_path, index=False)

    print(f"Success! Total Rows: {len(merged_df)}, Total Columns: {len(merged_df.columns)}")

if __name__ == "__main__":
    main()
