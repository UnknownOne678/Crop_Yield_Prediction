import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

def plot_pairplot(df):
    sns.pairplot(data=df)
    plt.show()

def plot_crop_yield_over_time(df):
    yearly_data = df.groupby('Year')['hg/ha_yield'].mean().reset_index()
    plt.figure(figsize=(10, 6))
    plt.plot(yearly_data['Year'], yearly_data['hg/ha_yield'], marker='o', color='blue')
    plt.title('Crop Yield Over Time', fontsize=16)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Crop Yield (hg/ha)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

def plot_top_10_areas_by_yield(df):
    area_yield = df.groupby("Area", as_index=False)["hg/ha_yield"].mean()
    top_areas = area_yield.sort_values(by="hg/ha_yield", ascending=False).head(20)
    plt.figure(figsize=(12, 6))
    sns.barplot(x="Area", y="hg/ha_yield", data=top_areas, palette="viridis")
    plt.title("Top Areas by Average Crop Yield", fontsize=14)
    plt.xlabel("Area", fontsize=12)
    plt.ylabel("Average Yield (hg/ha)", fontsize=12)
    plt.xticks(rotation=45, fontsize=10)
    plt.tight_layout()
    plt.show()

def plot_crop_yield_distribution_by_area(df):
    plt.figure(figsize=(30, 8))
    sns.barplot(x='Area', y='hg/ha_yield', data=df, palette='Set3')
    plt.title('Crop Yield Distribution by Area', fontsize=16)
    plt.xlabel('Area', fontsize=12)
    plt.ylabel('Crop Yield (hg/ha)', fontsize=12)
    plt.xticks(rotation=90)
    plt.show()

def plot_area_distribution_by_pesticides(df):
    plt.figure(figsize=(30, 8))
    sns.barplot(x='Area', y="pesticides_tonnes", data=df, palette='Set3')
    plt.title('Area Distribution by Pesticides (Tonnes)', fontsize=16)
    plt.xlabel('Area', fontsize=12)
    plt.ylabel('Pesticides (Tonnes)', fontsize=12)
    plt.xticks(rotation=90)
    plt.show()

def plot_pesticides_and_yield_over_years(df):
    sub_df = df[['Year', 'pesticides_tonnes', 'hg/ha_yield']]
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Pesticides Used (Tonnes)', color='tab:red')
    ax1.plot(sub_df['Year'], sub_df['pesticides_tonnes'], color='tab:red', label='Pesticides Used')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Yield (hg/ha)', color='tab:blue')
    ax2.plot(sub_df['Year'], sub_df['hg/ha_yield'], color='tab:blue', label='Yield')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    
    fig.suptitle('Pesticides Used and Yield Over Years')
    fig.tight_layout()
    plt.show()

def plot_relationship_pesticide_yield(df):
    data = df.sort_values('pesticides_tonnes')
    plt.figure(figsize=(10, 6))
    plt.plot(data['pesticides_tonnes'], data['hg/ha_yield'], marker='o', color='blue', label='Crop Yield')
    plt.title('Relationship Between Pesticide Usage and Crop Yield', fontsize=16)
    plt.xlabel('Pesticides Used (Tonnes)', fontsize=12)
    plt.ylabel('Crop Yield (hg/ha)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_crop_yield_over_pesticides(df):
    yearly_data = df.groupby('pesticides_tonnes')['hg/ha_yield'].mean().reset_index()
    plt.figure(figsize=(10, 6))
    plt.plot(yearly_data['pesticides_tonnes'], yearly_data['hg/ha_yield'], marker='o', color='blue')
    plt.title('Crop Yield Over Pesticides (Tonnes)', fontsize=16)
    plt.xlabel('Pesticides (Tonnes)', fontsize=12)
    plt.ylabel('Crop Yield (hg/ha)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

def plot_pesticides_vs_crop_yield_scatter(df):
    plt.figure(figsize=(10, 6))
    plt.scatter(df['pesticides_tonnes'], df['hg/ha_yield'], color='green', alpha=0.7)
    plt.title('Pesticides Usage vs Crop Yield', fontsize=16)
    plt.xlabel('Pesticides Used (Tonnes)', fontsize=12)
    plt.ylabel('Crop Yield (hg/ha)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

def plot_pesticides_temp_yield(df):
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        df['pesticides_tonnes'], df['avg_temp'], 
        c=df['hg/ha_yield'], cmap='viridis', alpha=0.7, s=100
    )
    plt.colorbar(scatter, label='Crop Yield (hg/ha)')
    plt.title('Pesticides, Temperature, and Crop Yield', fontsize=16)
    plt.xlabel('Pesticides Used (Tonnes)', fontsize=12)
    plt.ylabel('Average Temperature (°C)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

def plot_histograms(df):
    # Plot the histogram for pesticides_tonnes
    plt.figure(figsize=(8, 5))
    sns.histplot(df['pesticides_tonnes'], bins=30, color='orange')
    plt.title("Histogram of Pesticide Usage (Tonnes)")
    plt.xlabel("Pesticide Usage (tonnes)")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.show()

    # Plot the histogram for average_rain_fall_mm_per_year
    plt.figure(figsize=(8, 5))
    sns.histplot(df['average_rain_fall_mm_per_year'], bins=20, color='green')
    plt.title("Histogram of Average Rainfall (mm/year)")
    plt.xlabel("average_rain_fall_mm_per_year")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.show()

    # Plot the histogram for avg_temp
    plt.figure(figsize=(8, 5))
    sns.histplot(df['avg_temp'], bins=20, color='Blue')
    plt.title("Histogram of Average Temperature")
    plt.xlabel("avg_temp")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.show()

    # Plot the histogram for hg/ha_yield
    plt.figure(figsize=(8, 5))
    sns.histplot(df['hg/ha_yield'], bins=20, color='pink')
    plt.title("Histogram of Production (hg/ha_yield)")
    plt.xlabel("hg/ha_yield")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.show()

def plot_all_columns_distribution(df):
    sns.set(style="whitegrid")
    for column in df.columns:
        plt.figure(figsize=(8, 4))
        if pd.api.types.is_numeric_dtype(df[column]):
            sns.histplot(df[column], kde=True, color='skyblue')
            plt.title("Count Plot of " + column)
            plt.xlabel(column)
            plt.ylabel("Frequency")
        else:
            sns.countplot(x=column, data=df, palette='Set2')
            plt.title("Count Plot of " + column)
            plt.xlabel(column)
            plt.ylabel("Count")
            plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

def plot_nepal_crop_yield(df):
    nepal_data = df[df["Area"] == "Nepal"]
    if not nepal_data.empty:
        plt.figure(figsize=(14, 8))
        sns.barplot(
            data=nepal_data, x="Year", y="hg/ha_yield", hue="Item", palette="viridis"
        )
        plt.title("Crop Yield by Item over Time in Nepal", fontsize=16)
        plt.xlabel("Year", fontsize=14)
        plt.ylabel("Crop Yield (hg/ha)", fontsize=14)
        plt.xticks(rotation=45, fontsize=12)
        plt.legend(title="Crop Item", loc="upper left", bbox_to_anchor=(1, 1))
        plt.tight_layout()
        plt.show()

def plot_correlation_heatmap(df):
    df_numerical = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(10, 8))
    sns.heatmap(df_numerical.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()

def run_all_visualizations(df):
    print("Running visualizations...")
    plot_crop_yield_over_time(df)
    plot_top_10_areas_by_yield(df)
    plot_correlation_heatmap(df)
    print("Visualizations complete.")

if __name__ == "__main__":
    df = pd.read_csv('Dataset_yield_df_cleaned.csv')
    run_all_visualizations(df)
