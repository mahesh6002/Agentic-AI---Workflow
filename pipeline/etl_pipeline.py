import os
import uuid
import tiktoken
import glob
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, input_file_name, concat_ws, collect_list, explode, udf, trim, regexp_replace, length
from pyspark.sql.types import ArrayType, StringType
from config.settings import settings, ConfigurationError

def get_spark_session() -> SparkSession:
    """Initializes and returns a SparkSession based on environment mode."""
    builder = SparkSession.builder.appName("AgenticAI-ETL")
    
    if settings.ENV_MODE == "production":
        if settings.SPARK_MASTER == "databricks":
            builder = builder.config("spark.databricks.service.address", settings.DATABRICKS_HOST) \
                             .config("spark.databricks.service.token", settings.DATABRICKS_TOKEN) \
                             .config("spark.databricks.service.clusterId", settings.DATABRICKS_CLUSTER_ID)
        else:
            builder = builder.master(settings.SPARK_MASTER)
    else:
        builder = builder.master(settings.SPARK_MASTER)
        builder = builder.config("spark.sql.warehouse.dir", os.path.join(os.getcwd(), "spark-warehouse"))
        
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark

@udf(returnType=ArrayType(StringType()))
def split_into_chunks_udf(text: str) -> list:
    """UDF to chunk text into blocks of max 512 tokens using tiktoken."""
    if not text:
        return []
    
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
    except Exception:
        encoding = tiktoken.encoding_for_model("gpt-4")
        
    tokens = encoding.encode(text)
    chunks = []
    max_tokens = 512
    
    for i in range(0, len(tokens), max_tokens):
        chunk_tokens = tokens[i : i + max_tokens]
        chunks.append(encoding.decode(chunk_tokens))
        
    return chunks

@udf(returnType=StringType())
def generate_uuid_udf() -> str:
    """UDF to generate a unique chunk ID."""
    return str(uuid.uuid4())

def run_etl_spark(raw_path: str, processed_path: str) -> str:
    """ETL run using PySpark."""
    spark = get_spark_session()
    
    df_raw = spark.read.text(os.path.join(raw_path, "*.txt")) \
                       .withColumn("source_file", input_file_name())
                       
    cleaned_df = df_raw.filter(col("value").isNotNull()) \
                       .withColumn("cleaned_value", regexp_replace(col("value"), "\\s+", " ")) \
                       .withColumn("cleaned_value", trim(col("cleaned_value"))) \
                       .filter(length(col("cleaned_value")) >= 50)
                       
    grouped_df = cleaned_df.groupBy("source_file") \
                           .agg(concat_ws(" ", collect_list("cleaned_value")).alias("full_text"))
                           
    chunks_df = grouped_df.withColumn("chunks", split_into_chunks_udf(col("full_text"))) \
                          .withColumn("chunk_text", explode(col("chunks"))) \
                          .withColumn("chunk_id", generate_uuid_udf()) \
                          .select("chunk_id", "source_file", "chunk_text")
                          
    chunks_df.write.mode("overwrite").parquet(processed_path)
    return processed_path

def run_etl_pure_python(raw_path: str, processed_path: str) -> str:
    """Fallback pure-Python implementation of ETL pipeline using pandas/tiktoken."""
    txt_files = glob.glob(os.path.join(raw_path, "*.txt"))
    chunks_list = []
    
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
    except Exception:
        encoding = tiktoken.encoding_for_model("gpt-4")
        
    for file_path in txt_files:
        filename = os.path.abspath(file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            
        cleaned_lines = []
        for line in lines:
            line_clean = " ".join(line.split()).strip()
            if len(line_clean) >= 50:
                cleaned_lines.append(line_clean)
                
        full_text = " ".join(cleaned_lines)
        if not full_text:
            continue
            
        tokens = encoding.encode(full_text)
        max_tokens = 512
        for i in range(0, len(tokens), max_tokens):
            chunk_tokens = tokens[i : i + max_tokens]
            chunk_text = encoding.decode(chunk_tokens)
            chunks_list.append({
                "chunk_id": str(uuid.uuid4()),
                "source_file": filename,
                "chunk_text": chunk_text
            })
            
    df = pd.DataFrame(chunks_list)
    os.makedirs(processed_path, exist_ok=True)
    
    # Write to a chunks.parquet inside the folder so it looks like spark folder structure
    out_file = os.path.join(processed_path, "chunks.parquet")
    df.to_parquet(out_file, index=False)
    
    return processed_path

def run_etl() -> str:
    """Runs the ETL pipeline, falling back to pure Python if PySpark fails."""
    raw_path = settings.RAW_DATA_PATH
    processed_path = settings.PROCESSED_DATA_PATH
    
    if not os.path.exists(raw_path):
        os.makedirs(raw_path, exist_ok=True)
        
    txt_files = [f for f in os.listdir(raw_path) if f.endswith(".txt")]
    if not txt_files:
        raise FileNotFoundError(f"No raw text files found in {raw_path}")
        
    try:
        return run_etl_spark(raw_path, processed_path)
    except Exception as e:
        # Fall back to pure Python
        print(f"[!] Spark failed: {e}. Falling back to pure Python ETL...")
        return run_etl_pure_python(raw_path, processed_path)

if __name__ == "__main__":
    print("Running ETL Pipeline...")
    out_path = run_etl()
    print(f"ETL completed. Parquet chunks saved to: {out_path}")
