import pickle
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
#import seaborn as sns
#import matplotlib.pyplot as plt
import csv
import xml.etree.ElementTree as ET
import CityMap
from IPython.display import display


def load_model():
    with open("categorizer.pk1", "rb") as model_file:
        model = pickle.load(model_file)
    with open("vectorizer.pk1", "rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    return model, vectorizer

def run_city_reporter(city, category):
    # Load daily news, run through nb, pick out city and category for reporter
    model, vectorizer = load_model()
    #news_articles = pd.read_csv('Daily_News.csv', encoding='ISO-8859-1') # Issue with the first character in Summary title
    news_articles = pd.read_csv('Daily_News.csv', encoding='utf-8-sig')
    news_articles.columns = news_articles.columns.str.strip().str.lower()
    
    category = category.upper()



    CITY_MAPS = {
    "Phoenix": CityMap.Phoenix_cities,
    "Los Angeles": CityMap.Los_Angeles_cities,
    "Las Vegas": CityMap.Las_Vegas_cities,
    "San Diego": CityMap.San_Diego_cities,
    }

    CITY_HEURISTICS = {
    "Phoenix": CityMap.Phoenix_heuristics,
    "Los Angeles": CityMap.Los_Angeles_heuristics,
    "Las Vegas": CityMap.Las_Vegas_heuristics,
    "San Diego": CityMap.San_Diego_heuristics,
    }
    
    city_graph = CITY_MAPS[city]  


    valid_locations = {city, *city_graph[city].keys()}  # city + its suburbs

    # (optional but smart) normalize case/whitespace so you don’t lose matches
    news_articles["location_norm"] = news_articles["location"].astype(str).str.strip().str.lower()
    valid_norm = {x.strip().lower() for x in valid_locations}
    
    news_in_reporters_city = news_articles[news_articles["location_norm"].isin(valid_norm)]
    
    
    news_for_model = (
        news_in_reporters_city['summary']
        + " "
        + news_in_reporters_city['text']
    )
    
    vectorized_news_for_model = vectorizer.transform(news_for_model)
    prediction = model.predict(vectorized_news_for_model)
    
    #print(prediction)
    
    mask = prediction == category
    matched_articles = news_in_reporters_city[mask]
    display(
        matched_articles[["summary", "text", "location"]]
    )
    for target_location in matched_articles["location"].unique():
        cost, path = CityMap.a_star_search(city_graph, CITY_HEURISTICS[city], city, target_location)
        #print(target_location, cost, path)
        
        CityMap.draw_city_graph_and_heuristics(
            city_graph,
            CITY_HEURISTICS[city],
            f"Path cost = {cost}",
            path
        )

