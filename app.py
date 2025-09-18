#app
# PLP2025 - Python - Python Frameworks Assignment
# Part 1: Data Loading and Basic Exploration
# Import libraries
#import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# %% [markdown]
# 1. Load the data

# %%
#Data: COVID-19 Open Research Dataset Challenge (CORD-19)
# Load 100,000 rows from the dataset in my drive - 100,00 rows due to memory load
data = pd.read_csv('metadata.csv', nrows=10000)
print(data.head())

# %% [markdown]
# **2. Basic data exploration**
# 

# %%
#Check the DataFrame dimensions (rows, columns)
print(data.shape)
#Identify data types of each column
print(data.dtypes)
#Check for missing values in important columns
print(data[['title', 'abstract', 'publish_time']].isnull().sum())

# %%
#Generate basic statistics for numerical columns
print("Basic statistics for numerical columns:")
print(data.describe())

# %% [markdown]
# **Part 2: Data Cleaning and Preparation**

# %% [markdown]
# 3. Handle missing data

# %%
# Identify columns with many missing values
missing_values = data.isnull().sum()
print("Missing values per column:")
print(missing_values)

# Identify columns to potentially drop (e.g., more than 50% missing)
cols_to_drop = missing_values[missing_values > len(data) * 0.5].index.tolist()
print(f"\nColumns with more than 50% missing values (consider dropping): {cols_to_drop}")

# Separate columns by data type
numerical_cols = data.select_dtypes(include=np.number).columns
string_cols = data.select_dtypes(include='object').columns

# Fill missing numerical values with the mean of their respective columns
data[numerical_cols] = data[numerical_cols].fillna(data[numerical_cols].mean())

# Fill missing string values with a placeholder
data[string_cols] = data[string_cols].fillna('Unknown')

print("\nMissing values after filling:")
print(data.isnull().sum())

# %%
# Drop columns with more than 50% missing values
data_cleaned = data.drop(columns=cols_to_drop)

print("DataFrame after dropping columns with many missing values:")
print(data_cleaned.head())
print("\nShape of the cleaned DataFrame:", data_cleaned.shape)

# %% [markdown]
# 3. Prepare data for analysis

# %%
#Convert date columns to datetime format
data_cleaned['publish_time'] = pd.to_datetime(data_cleaned['publish_time'], errors='coerce', format='mixed')
# The 'last_update_date' column was dropped in a previous step, so we remove the line below.
# data_cleaned['last_update_date'] = pd.to_datetime(data_cleaned['last_update_date'], errors='coerce', format='mixed')

print("Converted 'publish_time' to datetime objects.")
# Display the data types to confirm the change
print(data_cleaned['publish_time'].dtypes)

# %%
# Extract the year from the 'publish_time' column
data_cleaned['publication_year'] = data_cleaned['publish_time'].dt.year

print("Added 'publication_year' column.")
# Display the first few rows to show the new column
#display(data_cleaned.head())

# %% [markdown]
# **Part 3: Data Analysis and Visualization**

# %% [markdown]
# 5. Perform basic analysis

# %%
# Count the number of papers by publication year
papers_per_year = data_cleaned['publication_year'].value_counts().sort_index()

print("Number of papers published per year:")
print(papers_per_year)

# %%
# Identify the top journals by counting the occurrences of each journal
top_journals = data_cleaned['journal'].value_counts().head(10)

print("Top 10 journals publishing in this dataset:")
print(top_journals)

# %%
from collections import Counter
import re

# Combine all titles into a single string
all_titles = ' '.join(data_cleaned['title'].dropna().tolist())

# Remove punctuation and convert to lowercase
all_titles = re.sub(r'[^\w\s]', '', all_titles).lower()

# Split the string into words
words = all_titles.split()

# Count the frequency of each word
word_counts = Counter(words)

# Display the most common words
print("Most frequent words in titles:")
print(word_counts.most_common(20)) # Display top 20 most frequent words

# %% [markdown]
# 6. Create visualizations

# %%
# Plot the number of papers per year
plt.figure(figsize=(12, 6))
papers_per_year.plot(kind='bar')
plt.title('Number of Publications per Year')
plt.xlabel('Publication Year')
plt.ylabel('Number of Papers')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# %%
# Plot the top journals
plt.figure(figsize=(12, 6))
top_journals.plot(kind='bar')
plt.title('Top 10 Publishing Journals')
plt.xlabel('Journal')
plt.ylabel('Number of Papers')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# %%

# %%
from wordcloud import WordCloud, STOPWORDS

# Combine all titles into a single string
all_titles_text = ' '.join(data_cleaned['title'].dropna().tolist())

# Define stopwords (optional, you can add more or use a predefined list)
stopwords = set(STOPWORDS)
# Add more specific stopwords if needed, e.g., medical terms that are too common
# stopwords.update(['study', 'report', 'case', 'patient'])

# Generate the word cloud
wordcloud = WordCloud(width = 800, height = 800,
                background_color ='white',
                stopwords = stopwords,
                min_font_size = 10).generate(all_titles_text)

# Plot the word cloud
plt.figure(figsize = (8, 8), facecolor = None)
plt.imshow(wordcloud)
plt.axis("off")
plt.tight_layout(pad = 0)
plt.show()

# %%
# Count the number of papers by source
papers_by_source = data_cleaned['source_x'].value_counts()

# Plot the distribution of papers by source
plt.figure(figsize=(8, 6))
papers_by_source.plot(kind='bar')
plt.title('Distribution of Papers by Source')
plt.xlabel('Source')
plt.ylabel('Number of Papers')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Part 4: Streamlit Application**

# %% [markdown]
# 7. Build a simple Streamlit app

# %%
# Create a basic Streamlit layout with title and description
st.title('COVID-19 Open Research Dataset Analysis')
st.write('Exploring the COVID-19 Open Research Dataset Challenge (CORD-19)')

# %%
# Add interactive widgets for filtering in Streamlit

# Year range slider for publication year
min_year = int(data_cleaned['publication_year'].min())
max_year = int(data_cleaned['publication_year'].max())
year_filter = st.slider(
    'Select publication year range:',
    min_value=min_year,
    max_value=max_year,
    value=(min_year, max_year)
)

# Dropdown for journal selection
journal_options = ['All'] + sorted(data_cleaned['journal'].unique())
selected_journal = st.selectbox(
    'Select journal:',
    journal_options
)

# Filter data based on widget selections
filtered_data = data_cleaned[
    (data_cleaned['publication_year'] >= year_filter[0]) &
    (data_cleaned['publication_year'] <= year_filter[1])
]

if selected_journal != 'All':
    filtered_data = filtered_data[filtered_data['journal'] == selected_journal]

st.write(f"Filtered dataset: {filtered_data.shape[0]} records")
st.dataframe(filtered_data.head(20))

# %%
from wordcloud import WordCloud

# Display visualizations in Streamlit app

st.subheader('Number of Publications per Year')
fig_year, ax_year = plt.subplots(figsize=(10, 5))
filtered_data['publication_year'].value_counts().sort_index().plot(kind='bar', ax=ax_year)
ax_year.set_title('Number of Publications per Year')
ax_year.set_xlabel('Publication Year')
ax_year.set_ylabel('Number of Papers')
plt.tight_layout()
st.pyplot(fig_year)

st.subheader('Top 10 Publishing Journals')
top_journals_filtered = filtered_data['journal'].value_counts().head(10)
fig_journal, ax_journal = plt.subplots(figsize=(10, 5))
top_journals_filtered.plot(kind='bar', ax=ax_journal)
ax_journal.set_title('Top 10 Publishing Journals')
ax_journal.set_xlabel('Journal')
ax_journal.set_ylabel('Number of Papers')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
st.pyplot(fig_journal)

st.subheader('Word Cloud of Paper Titles')
titles_text = ' '.join(filtered_data['title'].dropna().tolist())
wordcloud_filtered = WordCloud(width=800, height=400, background_color='white', stopwords=stopwords).generate(titles_text)
fig_wc, ax_wc = plt.subplots(figsize=(10, 5))
ax_wc.imshow(wordcloud_filtered, interpolation='bilinear')
ax_wc.axis('off')
plt.tight_layout()
st.pyplot(fig_wc)

# %%
# Display a sample of the filtered_data DataFrame
print(filtered_data.sample(5))


