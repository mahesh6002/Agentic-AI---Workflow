import os
import json
import glob
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from pyspark.sql.functions import col
from pipeline.etl_pipeline import get_spark_session
from config.settings import settings

def build_index_spark(processed_path: str, index_path: str, map_path: str) -> None:
    """Builds FAISS index using PySpark."""
    from pyspark.sql.functions import pandas_udf
    
    # Initialize SparkSession first
    spark = get_spark_session()
    
    # Define pandas_udf dynamically so it doesn't trigger import-time parse errors
    @pandas_udf("array<float>")
    def embed_chunks_udf(texts: pd.Series) -> pd.Series:
        """Pandas UDF to embed text chunks in batch on Spark workers."""
        model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
        embeddings = model.encode(texts.tolist(), show_progress_bar=False)
        return pd.Series([arr.tolist() for arr in embeddings])
        
    df_chunks = spark.read.parquet(processed_path)
    df_embedded = df_chunks.withColumn("embedding", embed_chunks_udf(col("chunk_text")))
    rows = df_embedded.select("chunk_id", "source_file", "chunk_text", "embedding").collect()
    
    if not rows:
        raise ValueError("No data found in Parquet chunks to build index.")
        
    embeddings = [row["embedding"] for row in rows]
    embeddings_np = np.array(embeddings, dtype=np.float32)
    
    dimension = settings.EMBEDDING_DIMENSION
    if embeddings_np.shape[1] != dimension:
        raise ValueError(
            f"Embedding dimension mismatch. Expected {dimension}, got {embeddings_np.shape[1]}"
        )
        
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings_np)
    
    chunk_map = {}
    for idx, row in enumerate(rows):
        chunk_map[str(idx)] = {
            "chunk_id": row["chunk_id"],
            "source_file": row["source_file"],
            "chunk_text": row["chunk_text"]
        }
        
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    os.makedirs(os.path.dirname(map_path), exist_ok=True)
    
    faiss.write_index(index, index_path)
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(chunk_map, f, indent=2, ensure_ascii=False)

def build_index_pure_python(processed_path: str, index_path: str, map_path: str) -> None:
    """Pure-Python implementation to build FAISS index using pandas and sentence-transformers."""
    # Find all parquet files in processed_path directory
    if os.path.isdir(processed_path):
        parquet_files = glob.glob(os.path.join(processed_path, "**/*.parquet"), recursive=True)
    else:
        parquet_files = [processed_path] if processed_path.endswith(".parquet") else []
        
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {processed_path}")
        
    dfs = []
    for f_path in parquet_files:
        try:
            dfs.append(pd.read_parquet(f_path))
        except Exception as e:
            print(f"[!] Warning: failed to read {f_path}: {e}")
            
    if not dfs:
        raise ValueError(f"Could not load any data from Parquet files in {processed_path}")
        
    df = pd.concat(dfs, ignore_index=True)
    
    # Generate embeddings
    model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
    texts = df["chunk_text"].tolist()
    embeddings = model.encode(texts, show_progress_bar=False)
    embeddings_np = np.array(embeddings, dtype=np.float32)
    
    dimension = settings.EMBEDDING_DIMENSION
    if embeddings_np.shape[1] != dimension:
        raise ValueError(
            f"Embedding dimension mismatch. Expected {dimension}, got {embeddings_np.shape[1]}"
        )
        
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings_np)
    
    chunk_map = {}
    for idx, row in df.iterrows():
        chunk_map[str(idx)] = {
            "chunk_id": str(row["chunk_id"]),
            "source_file": str(row["source_file"]),
            "chunk_text": str(row["chunk_text"])
        }
        
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    os.makedirs(os.path.dirname(map_path), exist_ok=True)
    
    faiss.write_index(index, index_path)
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(chunk_map, f, indent=2, ensure_ascii=False)

def build_index() -> None:
    """Builds FAISS index from processed chunks parquet, falling back to pure Python if PySpark fails."""
    processed_path = settings.PROCESSED_DATA_PATH
    index_path = settings.FAISS_INDEX_PATH
    map_path = settings.CHUNK_MAP_PATH
    
    if not os.path.exists(processed_path):
        raise FileNotFoundError(f"Processed Parquet chunks not found at: {processed_path}. Run ETL first.")
        
    try:
        build_index_spark(processed_path, index_path, map_path)
    except Exception as e:
        print(f"[!] Spark build failed: {e}. Falling back to pure Python build...")
        build_index_pure_python(processed_path, index_path, map_path)
        
    print(f"[+] FAISS Index built successfully.")

if __name__ == "__main__":
    print("Building FAISS Index...")
    build_index()
