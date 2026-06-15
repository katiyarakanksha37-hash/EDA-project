# ==========================================
# ZOMATO RESTAURANT DATA ANALYSIS PROJECT
# ==========================================

# Install WordCloud (if needed)
!pip install wordcloud

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

# Display settings
pd.set_option('display.max_columns', None)

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("zomato.csv")

# First 5 rows
df.head()

# Dataset Info
print(df.info())

# Shape
print("Rows, Columns:", df.shape)

# ==========================================
# DATA CLEANING
# ==========================================

# Missing Values
print(df.isnull().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# Fill Missing Values

for col in df.columns:
    if df[col].dtype == 'object':
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

# ==========================================
# CLEAN RATING COLUMN
# ==========================================

if 'rate' in df.columns:

    df['rate'] = df['rate'].astype(str)

    df['rate'] = df['rate'].str.replace('/5', '')

    df['rate'] = df['rate'].replace('NEW', np.nan)

    df['rate'] = df['rate'].replace('-', np.nan)

    df['rate'] = pd.to_numeric(df['rate'])

    df['rate'].fillna(df['rate'].median(), inplace=True)

# ==========================================
# CLEAN COST COLUMN
# ==========================================

if 'approx_cost(for two people)' in df.columns:

    df['approx_cost(for two people)'] = (
        df['approx_cost(for two people)']
        .astype(str)
        .str.replace(',', '')
    )

    df['approx_cost(for two people)'] = pd.to_numeric(
        df['approx_cost(for two people)'],
        errors='coerce'
    )

# ==========================================
# DESCRIPTIVE STATISTICS
# ==========================================

print(df.describe())

# ==========================================
# TOP LOCATIONS
# ==========================================

plt.figure(figsize=(10,6))

top_locations = df['location'].value_counts().head(10)

sns.barplot(
    x=top_locations.values,
    y=top_locations.index
)

plt.title("Top Restaurant Locations")
plt.show()

# ==========================================
# TOP CUISINES
# ==========================================

cuisine_count = (
    df['cuisines']
    .dropna()
    .str.split(',')
    .explode()
    .str.strip()
)

top_cuisines = cuisine_count.value_counts().head(15)

plt.figure(figsize=(10,6))

sns.barplot(
    x=top_cuisines.values,
    y=top_cuisines.index
)

plt.title("Top 15 Cuisines")
plt.show()

# ==========================================
# CUISINE VS RATING
# ==========================================

if 'rate' in df.columns:

    cuisine_rating = (
        df.groupby('cuisines')['rate']
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    plt.figure(figsize=(10,6))

    sns.barplot(
        x=cuisine_rating.values,
        y=cuisine_rating.index
    )

    plt.title("Top Rated Cuisines")
    plt.show()

# ==========================================
# PRICE VS RATING
# ==========================================

if ('rate' in df.columns and
    'approx_cost(for two people)' in df.columns):

    plt.figure(figsize=(8,6))

    sns.scatterplot(
        x='approx_cost(for two people)',
        y='rate',
        data=df
    )

    plt.title("Price vs Rating")
    plt.show()

# ==========================================
# ONLINE ORDER VS RATING
# ==========================================

if ('online_order' in df.columns and
    'rate' in df.columns):

    plt.figure(figsize=(6,5))

    sns.boxplot(
        x='online_order',
        y='rate',
        data=df
    )

    plt.title("Online Order vs Rating")
    plt.show()

# ==========================================
# TABLE BOOKING VS RATING
# ==========================================

if ('book_table' in df.columns and
    'rate' in df.columns):

    plt.figure(figsize=(6,5))

    sns.boxplot(
        x='book_table',
        y='rate',
        data=df
    )

    plt.title("Table Booking vs Rating")
    plt.show()

# ==========================================
# HEATMAP
# ==========================================

numeric_cols = df.select_dtypes(include=np.number)

plt.figure(figsize=(10,8))

sns.heatmap(
    numeric_cols.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")
plt.show()

# ==========================================
# WORD CLOUD - CUISINES
# ==========================================

text = " ".join(df['cuisines'].dropna())

wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color='white'
).generate(text)

plt.figure(figsize=(12,6))

plt.imshow(wordcloud)

plt.axis('off')

plt.title("Cuisine Word Cloud")

plt.show()

# ==========================================
# WORD CLOUD - REVIEWS
# ==========================================

if 'reviews_list' in df.columns:

    reviews_text = " ".join(
        df['reviews_list'].astype(str)
    )

    wordcloud = WordCloud(
        width=1000,
        height=500,
        background_color='white'
    ).generate(reviews_text)

    plt.figure(figsize=(12,6))

    plt.imshow(wordcloud)

    plt.axis('off')

    plt.title("Review Word Cloud")

    plt.show()

# ==========================================
# CORRELATION
# ==========================================

if ('rate' in df.columns and
    'approx_cost(for two people)' in df.columns):

    corr = df[
        ['rate',
         'approx_cost(for two people)']
    ].corr()

    print("\nCorrelation:")
    print(corr)

# ==========================================
# BUSINESS INSIGHTS
# ==========================================

print("\n----- KEY INSIGHTS -----")

print("1. Identify highest rated cuisines.")
print("2. Determine restaurant hotspot locations.")
print("3. Analyze relationship between cost and ratings.")
print("4. Compare ratings based on online ordering.")
print("5. Compare ratings based on table booking.")

# ==========================================
# SAVE CLEANED DATASET
# ==========================================

df.to_csv(
    "zomato_cleaned.csv",
    index=False
)

print("Cleaned dataset saved successfully!")