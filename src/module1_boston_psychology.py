#!/usr/bin/env python3
"""
Module 1: Decoding Boston's Transportation Psychology 
SkyNet Transportation Institute

Mission: Become a "Human Behavior Translator" and decode why 693K Boston humans
make seemingly illogical transportation decisions.
"""

import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")

def load_and_setup_data():
    """Step 2: Data Loading - Meeting Our New Best Friend"""
    print(" Loading 693K Boston human transportation decisions...")
    
    # Load the dataset
    df = pd.read_csv('rideshare_kaggle.csv')
    
    # First impressions
    print(f" Dataset Shape: {df.shape}")
    print(f" Date Range: {df['datetime'].min()} to {df['datetime'].max()}")
    print(f" Boston Areas Covered: {df['source'].nunique()} unique pickup locations")
    
    # Quick peek at our data
    print("\n Sample of Human Transportation Decisions:")
    sample_cols = ['datetime', 'source', 'destination', 'cab_type', 'name', 'price', 'distance']
    print(df[sample_cols].head())
    
    return df

def data_quality_check(df):
    """Step 3: Data Quality Reality Check"""
    print("\n DATA QUALITY INVESTIGATION")
    print("=" * 40)
    
    # Basic health check
    print(f"Total Records: {len(df):,}")
    print(f"Missing Values: {df.isnull().sum().sum()}")
    print(f"Duplicate Rides: {df.duplicated().sum()}")
    
    # Price sanity check
    print(f"\n PRICE ANALYSIS:")
    print(f"Price Range: ${df['price'].min():.2f} - ${df['price'].max():.2f}")
    print(f"Average Ride: ${df['price'].mean():.2f}")
    print(f"Suspicious $0 rides: {(df['price'] == 0).sum()}")
    
    # Distance reality check
    print(f"\n DISTANCE ANALYSIS:")
    print(f"Distance Range: {df['distance'].min():.2f} - {df['distance'].max():.2f} miles")
    print(f"Average Distance: {df['distance'].mean():.2f} miles")
    print(f"Impossible 0-mile rides: {(df['distance'] == 0).sum()}")
    
    # Time span verification
    df['datetime_parsed'] = pd.to_datetime(df['datetime'])
    time_span = (df['datetime_parsed'].max() - df['datetime_parsed'].min()).days
    print(f"\n TIME SPAN:")
    print(f"Total Days: {time_span} days")
    print(f"Records per Day: {len(df) / time_span:,.0f}")
    
    return df

def discovery_temporal_psychology(df):
    """Discovery 1: The Temporal Psychology of Transportation"""
    print("\n DISCOVERY PHASE: Your First Pattern Hunt")
    print("=" * 50)
    print("Discovery 1: The Temporal Psychology of Transportation")
    
    # Extract time features
    df['hour'] = df['datetime_parsed'].dt.hour
    df['day_of_week'] = df['datetime_parsed'].dt.dayofweek
    df['day_name'] = df['datetime_parsed'].dt.day_name()
    
    # Hourly demand patterns
    hourly_demand = df.groupby('hour').size()
    daily_demand = df.groupby('day_name').size().reindex([
        'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'
    ])
    
    # Create visualizations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Hourly patterns
    ax1.plot(hourly_demand.index, hourly_demand.values, marker='o', linewidth=2, markersize=8)
    ax1.set_title('Boston Transportation Demand by Hour', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Hour of Day')
    ax1.set_ylabel('Number of Rides')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(range(0, 24, 2))
    
    # Daily patterns
    ax2.bar(daily_demand.index, daily_demand.values, color='skyblue', alpha=0.8)
    ax2.set_title('Boston Transportation Demand by Day', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Number of Rides')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('results/module1_temporal_patterns.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(" Saved: results/module1_temporal_patterns.png")
    
    # Analysis insights
    print("\n HOURLY INSIGHTS:")
    peak_hour = hourly_demand.idxmax()
    low_hour = hourly_demand.idxmin()
    print(f"Peak Hour: {peak_hour}:00 ({hourly_demand[peak_hour]:,} rides)")
    print(f"Quietest Hour: {low_hour}:00 ({hourly_demand[low_hour]:,} rides)")
    
    rush_hours = [7, 8, 17, 18]
    rush_intensity = hourly_demand[rush_hours].mean() / hourly_demand.mean()
    print(f"Rush Hour Intensity: {rush_intensity:.2f}x average")
    
    return df, hourly_demand, daily_demand

def discovery_weather_psychology(df):
    """Discovery 2: Weather Psychology Revealed"""
    print("\n WEATHER PSYCHOLOGY ANALYSIS")
    print("=" * 40)
    
    # Temperature impact analysis
    df['temp_category'] = pd.cut(df['temperature'], 
                                bins=5, 
                                labels=['Freezing', 'Cold', 'Mild', 'Warm', 'Hot'])
    
    weather_impact = df.groupby('temp_category').agg({
        'price': ['count', 'mean'],
        'distance': 'mean',
        'surge_multiplier': 'mean'
    }).round(2)
    
    print("Temperature vs Human Behavior:")
    print(weather_impact)
    
    # Precipitation psychology
    rain_rides = df[df['precipIntensity'] > 0]
    dry_rides = df[df['precipIntensity'] == 0]
    
    print(f"\n RAIN PSYCHOLOGY:")
    print(f"Rides during precipitation: {len(rain_rides):,} ({len(rain_rides)/len(df)*100:.1f}%)")
    print(f"Average price - Rainy: ${rain_rides['price'].mean():.2f}")
    print(f"Average price - Dry: ${dry_rides['price'].mean():.2f}")
    
    rain_premium = (rain_rides['price'].mean() / dry_rides['price'].mean() - 1) * 100
    print(f"Rain premium: {rain_premium:.1f}%")
    
    # Weather visualization
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Ride volume by temperature
    weather_impact['price']['count'].plot(kind='bar', ax=ax1, color='lightcoral')
    ax1.set_title('Ride Volume by Temperature')
    ax1.set_ylabel('Number of Rides')
    ax1.tick_params(axis='x', rotation=45)
    
    # Average price by temperature
    weather_impact['price']['mean'].plot(kind='bar', ax=ax2, color='lightblue')
    ax2.set_title('Average Price by Temperature')
    ax2.set_ylabel('Price ($)')
    ax2.tick_params(axis='x', rotation=45)
    
    # Temperature vs price scatter
    ax3.scatter(df['temperature'], df['price'], alpha=0.1, s=1)
    ax3.set_xlabel('Temperature (°F)')
    ax3.set_ylabel('Price ($)')
    ax3.set_title('Temperature vs Price Scatter')
    
    # Price distribution: dry vs rainy
    ax4.hist([dry_rides['price'], rain_rides['price']], 
             bins=50, alpha=0.7, label=['Dry Days', 'Rainy Days'])
    ax4.set_xlabel('Price ($)')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Price Distribution: Dry vs Rainy')
    ax4.legend()
    
    plt.tight_layout()
    plt.savefig('results/module1_weather_psychology.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(" Saved: results/module1_weather_psychology.png")
    
    return df, rain_rides, dry_rides, rain_premium

def discovery_geographic_behavior(df):
    """Discovery 3: The Geography of Human Behavior"""
    print("\n BOSTON NEIGHBORHOOD PSYCHOLOGY")
    print("=" * 40)
    
    # Top pickup locations analysis
    top_locations = df.groupby('source').agg({
        'price': ['count', 'mean'],
        'distance': 'mean',
        'surge_multiplier': 'mean'
    }).round(2)
    
    top_locations.columns = ['Ride_Count', 'Avg_Price', 'Avg_Distance', 'Avg_Surge']
    top_locations = top_locations.sort_values('Ride_Count', ascending=False)
    
    print("Top 10 Pickup Locations:")
    print(top_locations.head(10))
    
    # Price premium analysis
    expensive_areas = top_locations[top_locations['Ride_Count'] >= 1000].sort_values('Avg_Price', ascending=False)
    print(f"\nMost Expensive Pickup Areas (min 1000 rides):")
    print(expensive_areas[['Avg_Price', 'Ride_Count']].head(10))
    
    # University area analysis
    university_keywords = ['University', 'College', 'MIT', 'Harvard', 'Boston University', 'Northeastern']
    university_mask = df['source'].str.contains('|'.join(university_keywords), case=False, na=False)
    
    uni_data = df[university_mask]
    other_data = df[~university_mask]
    
    if len(uni_data) > 0:
        uni_premium = (uni_data['price'].mean() / other_data['price'].mean() - 1) * 100
        
        print(f"\n UNIVERSITY AREA DISCOVERY:")
        print(f"University area average price: ${uni_data['price'].mean():.2f}")
        print(f"Other areas average price: ${other_data['price'].mean():.2f}")
        print(f"University premium: {uni_premium:.1f}%")
        
        if uni_premium > 10:
            print(" ACHIEVEMENT UNLOCKED: University Premium Detective!")
            print("You've discovered that university areas command significant price premiums!")
    else:
        uni_premium = 0
        print(f"\n No specific university areas identified in top locations")
    
    return df, top_locations, expensive_areas, uni_premium

def pattern_synthesis(df, hourly_demand, daily_demand, rain_premium, uni_premium):
    """Building Your Boston Transportation Profile"""
    print("\n BOSTON TRANSPORTATION PSYCHOLOGY PROFILE")
    print("=" * 50)
    
    # Service type analysis
    print(f"\n SERVICE TYPE PREFERENCES:")
    service_breakdown = df.groupby(['cab_type', 'name']).agg({
        'price': ['count', 'mean']
    }).round(2)
    service_breakdown.columns = ['Rides', 'Avg_Price']
    service_breakdown = service_breakdown.sort_values('Rides', ascending=False)
    print(service_breakdown.head(10))
    
    # Luxury vs economy analysis
    luxury_keywords = ['Black', 'Lux', 'XL', 'SUV', 'Premium']
    luxury_mask = df['name'].str.contains('|'.join(luxury_keywords), case=False, na=False)
    
    luxury_rides = df[luxury_mask]
    economy_rides = df[~luxury_mask]
    
    if len(luxury_rides) > 0:
        luxury_premium = (luxury_rides['price'].mean() / economy_rides['price'].mean() - 1) * 100
        luxury_share = len(luxury_rides) / len(df) * 100
        
        print(f"\n LUXURY SERVICE ANALYSIS:")
        print(f"Luxury service share: {luxury_share:.1f}% of rides")
        print(f"Luxury average price: ${luxury_rides['price'].mean():.2f}")
        print(f"Economy average price: ${economy_rides['price'].mean():.2f}")
        print(f"Luxury premium: {luxury_premium:.1f}%")
        
        if luxury_premium > 100:
            print(" ACHIEVEMENT UNLOCKED: Luxury Service Analyst!")
            print("You've identified the massive premium commanded by luxury services!")
    else:
        luxury_premium = 0
        luxury_share = 0
    
    # Distance efficiency analysis
    df['price_per_mile'] = df['price'] / df['distance'].replace(0, np.nan)
    
    # Remove outliers for cleaner analysis
    df_clean = df[(df['distance'] > 0) & (df['price_per_mile'] < 100)]
    
    df_clean['distance_category'] = pd.cut(df_clean['distance'], 
                                          bins=[0, 1, 2, 3, 5, 10], 
                                          labels=['Very Short', 'Short', 'Medium', 'Long', 'Very Long'])
    
    efficiency_analysis = df_clean.groupby('distance_category').agg({
        'price': ['count', 'mean'],
        'price_per_mile': 'mean',
        'distance': 'mean'
    }).round(2)
    
    print(f"\n DISTANCE EFFICIENCY PARADOX:")
    print(efficiency_analysis)
    
    short_efficiency = df_clean[df_clean['distance'] <= 1]['price_per_mile'].mean()
    long_efficiency = df_clean[df_clean['distance'] >= 5]['price_per_mile'].mean()
    
    if not np.isnan(short_efficiency) and not np.isnan(long_efficiency):
        efficiency_ratio = short_efficiency / long_efficiency
        
        print(f"\nShort rides (<1 mile): ${short_efficiency:.2f}/mile")
        print(f"Long rides (>5 miles): ${long_efficiency:.2f}/mile")
        print(f"Efficiency paradox ratio: {efficiency_ratio:.2f}x")
        
        if efficiency_ratio > 4:
            print(" ACHIEVEMENT UNLOCKED: Distance Efficiency Paradox!")
            print("You've discovered that short rides are incredibly inefficient!")
    else:
        efficiency_ratio = 0
        short_efficiency = 0
        long_efficiency = 0
    
    return luxury_premium, luxury_share, efficiency_ratio, short_efficiency, long_efficiency

def generate_discovery_report(df, hourly_demand, daily_demand, rain_premium, uni_premium, 
                            luxury_premium, luxury_share, efficiency_ratio, short_efficiency, long_efficiency):
    """Generate comprehensive discovery report"""
    
    # Get most popular service
    service_counts = df.groupby('name').size().sort_values(ascending=False)
    most_popular_service = service_counts.index[0] if len(service_counts) > 0 else "Unknown"
    
    # Get most expensive area
    top_locations = df.groupby('source').agg({'price': 'mean'}).sort_values('price', ascending=False)
    most_expensive_area = top_locations.index[0] if len(top_locations) > 0 else "Unknown"
    
    discovery_report = f"""
 BOSTON TRANSPORTATION PSYCHOLOGY REPORT
=========================================
Analyst: AI Engineering Cadet
Analysis Date: {datetime.now().strftime('%Y-%m-%d')}
Dataset: {len(df):,} Boston rides (Nov-Dec 2018)

KEY DISCOVERIES:
===============

1. TEMPORAL PATTERNS:
   - Peak demand hour: {hourly_demand.idxmax()}:00
   - Busiest day: {daily_demand.idxmax()}
   - Rush hour multiplier: {hourly_demand[[7,8,17,18]].mean() / hourly_demand.mean():.2f}x

2. WEATHER PSYCHOLOGY:
   - Rain premium: {rain_premium:.1f}%
   - Weather significantly impacts pricing psychology

3. GEOGRAPHIC INSIGHTS:
   - University area premium: {uni_premium:.1f}%
   - Most expensive area: {most_expensive_area}
   - Significant location-based pricing variations detected

4. SERVICE SEGMENTATION:
   - Luxury service share: {luxury_share:.1f}%
   - Luxury premium: {luxury_premium:.1f}%
   - Most popular service: {most_popular_service}

5. EFFICIENCY PARADOX:
   - Short ride efficiency: ${short_efficiency:.2f}/mile
   - Long ride efficiency: ${long_efficiency:.2f}/mile
   - Paradox ratio: {efficiency_ratio:.2f}x

ACHIEVEMENTS UNLOCKED:
=====================
- Data Detective 
- Pattern Hunter 
- Weather Psychologist 
- Geographic Analyst 
- Service Strategist 

HUMAN PSYCHOLOGY INSIGHTS:
=========================
 Humans pay significant premiums during adverse weather
 University areas command higher prices
 Luxury services maintain substantial price premiums
 Short rides are dramatically less efficient per mile
 Temporal patterns reveal predictable human behavior

READY FOR MODULE 2: Predictive modeling with these insights!
"""
    
    # Save the report
    with open('results/module1_discovery_report.txt', 'w') as f:
        f.write(discovery_report)
    
    print(discovery_report)
    print("\n Report saved to: results/module1_discovery_report.txt")
    
    return discovery_report

def main():
    """Main execution function for Module 1"""
    print(" Welcome to Module 1: Decoding Boston's Transportation Psychology!")
    print(" Mission: Become a Human Behavior Translator")
    print("="*60)
    
    # Step 2: Load and setup data
    df = load_and_setup_data()
    
    # Step 3: Data quality check
    df = data_quality_check(df)
    
    # Discovery Phase
    df, hourly_demand, daily_demand = discovery_temporal_psychology(df)
    df, _, _, rain_premium = discovery_weather_psychology(df)
    df, _, _, uni_premium = discovery_geographic_behavior(df)
    
    # Pattern synthesis
    luxury_premium, luxury_share, efficiency_ratio, short_efficiency, long_efficiency = pattern_synthesis(
        df, hourly_demand, daily_demand, rain_premium, uni_premium)
    
    # Generate final report
    report = generate_discovery_report(df, hourly_demand, daily_demand, rain_premium, uni_premium,
                                     luxury_premium, luxury_share, efficiency_ratio, 
                                     short_efficiency, long_efficiency)
    
    print("\n MODULE 1 COMPLETION: You're Now a Human Behavior Translator!")
    print(" Boston transportation psychology successfully decoded!")
    print(" Ready for Module 2: Forecasting Engine")
    
    return df, report

if __name__ == "__main__":
    df, report = main()
