#!/usr/bin/env python
# coding: utf-8

# In[13]:


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("zudio_sales_data.csv")

# Feature engineering
df['Month_Num'] = pd.to_datetime(df['Order Date']).dt.month
df['Season'] = df['Month_Num'].map({
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Monsoon", 10: "Monsoon", 11: "Monsoon"
})

# Target variable
y = df['Quantity']

# Features
features = [
    'City', 'Category', 'Clothing Type', 'Store Type',
    'Selling Area Size (sq ft)', 'Staff Count',
    'Parking Availability', 'Month_Num', 'Season', 'Price'
]
X = df[features]

# Categorical & numerical split
cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()

# Fixed OneHotEncoder
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('cat', cat_pipeline, cat_cols),
    ('num', SimpleImputer(strategy='median'), num_cols)
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# HistGradientBoosting model
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', HistGradientBoostingRegressor(max_depth=10, learning_rate=0.1, max_iter=500, random_state=42))
])

# Train
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
rmse = mean_squared_error(y_test, preds, squared=False)
r2 = r2_score(y_test, preds)

print("RMSE:", rmse)
print("R² Score:", r2)


# In[15]:


from gradio.themes.base import Base 


# In[21]:


import gradio as gr
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from gradio.themes.base import Base 

# Load dataset
df = pd.read_csv("zudio_sales_data.csv")

# Target variable
y = df['Quantity']

# Features
features = [
    'City', 'Category', 'Clothing Type', 'Store Type',
    'Selling Area Size (sq ft)', 'Staff Count',
    'Parking Availability', 'Month', 'Price'
]
X = df[features]

# Preprocessing
cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('cat', cat_pipeline, cat_cols),
    ('num', SimpleImputer(strategy='median'), num_cols)
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model pipeline
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=200, random_state=42))
])

model.fit(X_train, y_train)

# Evaluation
preds = model.predict(X_test)
print("RMSE:", mean_squared_error(y_test, preds, squared=False))
print("R²:", r2_score(y_test, preds))

# Gradio interface function
def predict_quantity(city, category, clothing_type, store_type, area, staff, parking, month, price):
    input_df = pd.DataFrame([{
        'City': city,
        'Category': category,
        'Clothing Type': clothing_type,
        'Store Type': store_type,
        'Selling Area Size (sq ft)': area,
        'Staff Count': staff,
        'Parking Availability': parking,
        'Month': month,
        'Price': price
    }])
    prediction = model.predict(input_df)[0]
    return round(prediction, 2)

# Gradio UI

theme = Base(
    primary_hue="indigo",   # main color
    secondary_hue="rose",   # accent color
    neutral_hue="slate",    # background/neutral
    radius_size="lg",       # rounded corners (sm, md, lg, xl)
    font=["Poppins", "sans-serif"]  # custom font family
)


# demo = gr.Interface(
#     fn=predict_quantity,
#     inputs=[
#         gr.Textbox(label="City"),
#         gr.Textbox(label="Category"),
#         gr.Textbox(label="Clothing Type"),
#         gr.Textbox(label="Store Type"),
#         gr.Number(label="Selling Area Size (sq ft)"),
#         gr.Number(label="Staff Count"),
#         gr.Dropdown(["Available", "Not Available"], label="Parking Availability"),
#         gr.Textbox(label="Month"),
#         gr.Number(label="Price"),
#     ],
#     outputs=gr.Number(label="Predicted Quantity"),
#     title="Retail Sales Quantity Predictor",
#     description="Enter store & product details to estimate the quantity of items sold."
# )
# demo.launch()

iface = gr.Interface(
    fn=predict_quantity,
    inputs=[
        gr.Textbox(label="City"),
        # gr.Textbox(label="Category"),
        gr.Dropdown(['Women','Kids','Men'],label='Category'),
        # gr.Textbox(label="Clothing Type"),
        gr.Dropdown(['Dresses','Skirts','Hoodies','Jackets','Tops','Shoes','Jeans','Pants',
'Sweaters','T-shirts','Shirts'],label='Clothing Type'),
        # gr.Textbox(label="Store Type"),
        gr.Dropdown([ 'Owned','Rented'],label='Store Type'),
        gr.Number(label="Selling Area Size (sq ft)"),
        gr.Number(label="Staff Count"),
        gr.Dropdown(["Available", "Not Available"], label="Parking Availability"),
        gr.Dropdown([ 'January','February','March','April' , 'May','June','July','August', 'September','October','November','December'
 ],label="Month"),
        gr.Number(label="Price Per Unit"),
    ],
    outputs=gr.Number(label="Predicted Quantity Per Customer"),
    title="-: Zudio Sales Quantity Predictor :-",
    description="Enter the following detail and system will predict the quentity that can be sold with respect to the input.",
    theme=theme
)

iface.launch(share=True)


# In[ ]:


Store	Country	State	City	Category	Clothing Type	Store Number	Postal Code	Store Type	Store Open Date	Selling Area Size (sq ft)	Store Manager	Manager ID	Store Address	Contact Information	Operating Hours	Staff Count	Parking Availability	Security Features	Order ID	Order Date	Month	Customer ID	Customer Name	Product ID	Price	Quantity	Sales Profit
1	Zudio	India	Karnataka	Jalna	Women	Dresses	30	411084	Owned	2022-06-04	950	Lori Hill	M77	PSC 4147, Box 1289 APO AA 19737	(014)392-4112x860	10 AM - 7 PM	17	Not Available	Alarm	88240	2024-11-06	November	233084	Michele Ochoa	354	1958	5	3916.0


# In[1]:


import gradio as gr
import gradio.themes.base as base

theme = base.Base(
    primary_hue="indigo",   # main color
    secondary_hue="rose",   # accent color
    neutral_hue="slate",    # background/neutral
    radius_size="lg",       # rounded corners (sm, md, lg, xl)
    font=["Poppins", "sans-serif"]  # custom font family
)

def greet(name):
    return f"Hello {name}!"

demo = gr.Interface(fn=greet, inputs=[
    gr.Dropdown(['Dresses' 'Skirts' 'Hoodies' 'Jackets' 'Tops' 'Shoes' 'Jeans' 'Pants'
 'Sweaters' 'T-shirts' 'Shirts'],label='Store Type')
]
                    , outputs="text", theme=theme)
demo.launch()


# In[2]:


df['Store Type']


# In[5]:


df.groupby('Clothing Type')


# In[19]:


print(df['Month'].unique())

