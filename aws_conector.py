import boto3
import dotenv
import os
import pickle

def get_s3_client():

    """Initialize and return an S3 client"""

    dotenv.load_dotenv()
    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")

    s3_client = boto3.client('s3', aws_access_key_id=access_key, aws_secret_access_key=secret_key)
    return s3_client

def get_s3_object(bucket_name, filepath):

    """Get an object from S3"""

    s3_client = get_s3_client()
    response = s3_client.get_object(Bucket=bucket_name, Key=filepath)
    return response

def save_pkl_to_s3(bucket_name, filepath, df):
    """Save a PKL file to S3"""
    s3_client = get_s3_client()
    # Serialize data to a byte stream
    pickle_data = pickle.dumps(df)
    # Upload the byte stream to S3
    s3_client.put_object(Bucket=bucket_name, Key=filepath, Body=pickle_data)

def list_s3_files(bucket_name, prefix):
    """List all files in a specific S3 bucket with a given prefix"""
    s3_client = get_s3_client()
    response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix=prefix)
    files = [content['Key'] for content in response.get('Contents', [])]
    return files

def load_pkl_from_s3(bucket_name, filepath):
    """Load a PKL file from S3 into a DataFrame"""
    s3_client = get_s3_client()
    response = s3_client.get_object(Bucket=bucket_name, Key=filepath)
    # Deserialize the pickle data
    body = response['Body'].read()
    df = pickle.loads(body)
    return df