import pandas as pd
import numpy as np
from prophet import Prophet, serialize

def format_for_prophet(df, target_name):
    df['ds'] = df.index
    return df.rename(columns={target_name:'y'})

def add_time_features(df):
    df = df.copy()
    df['minute'] = df.index.minute
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['quarter']  = df.index.quarter
    df['dayofyear'] = df.index.dayofyear
    df['year'] = df.index.year
    return df

def select_price_target(df, target):
    non_target = [
        'Precio_medio_horario_final_suma_componentes_euro_MWh']
    non_target.remove(target)
    return df.drop(columns = non_target)

def extract_params(pr_model):
    return {attr: getattr(pr_model, attr) for attr in serialize.SIMPLE_ATTRIBUTES}