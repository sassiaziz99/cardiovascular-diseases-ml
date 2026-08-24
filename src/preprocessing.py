import pandas as pd

def clean_data(df):
    """
    Cleans the raw cardiovascular dataset.
    Takes a raw dataframe (as loaded from cardio_train.csv) and returns
    a cleaned dataframe ready for modeling.
    """
    df = df.copy()
    
    df['age_years'] = (df['age'] / 365.25).astype(int)
    
    # 2. Filter out invalid blood pressure values
    bad_bp = (
    (df['ap_hi'] < 70) | (df['ap_hi'] > 250) |
    (df['ap_lo'] < 40) | (df['ap_lo'] > 150) |
    (df['ap_lo'] > df['ap_hi']))
    
    df = df[~bad_bp]
    
    # 3. Filter out invalid height/weight values
    bad_hei_wei = (
    (df['height'] < 140) | (df['height'] > 220) |
    (df['weight'] < 30) | (df['weight'] > 180))
    
    df = df[~bad_hei_wei]
    
    # 4. Create BMI feature
    df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)
    
    # 5. Drop the id column
    df = df.drop('id', axis=1)
    
    # 6. Drop the original age column (keep only age_years)
    df = df.drop('age', axis=1)
    
    return df