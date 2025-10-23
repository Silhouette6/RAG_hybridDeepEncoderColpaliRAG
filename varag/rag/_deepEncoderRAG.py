import os
import json
import uuid
import logging
from typing import List, Dict, Any, Union, Tuple
import torch
import lancedb
import pyarrow as pa
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from varag.chunking import BaseChunker, FixedTokenChunker
import pandas as pd

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DeepEncoderRAG:
    """
    DeepEncoder-based RAG implementation using DeepSeek-OCR's compression capabilities
    """
    
    def __init__(
        self,
        deepencoder_model,  # DeepSeek-OCR DeepEncoder model
        text_embedding_model: SentenceTransformer,
        db: Union[lancedb.connect, None] = None,
        db_path: str = "~/deepencoder_rag_db",
        table_name: str = "deepencoder_rag_table",
        compression_ratio: int = 10,  # 压缩比例
        overwrite: bool = False,
    ):
        """
        Initialize DeepEncoderRAG
        
        Args:
            deepencoder_model: DeepSeek-OCR DeepEncoder model instance
            text_embedding_model: SentenceTransformer for text embeddings
            db: LanceDB connection
            db_path: Database path
            table_name: Table name for storage
            compression_ratio: Compression ratio (10x, 20x, etc.)
            overwrite: Whether to overwrite existing table
        """
        self.deepencoder_model = deepencoder_model
        self.text_embedding_model = text_embedding_model
        self.compression_ratio = compression_ratio
        
        if db is None:
            self.db = lancedb.connect(db_path)
        else:
            self.db = db
            
        self.table_name = table_name
        
        # Initialize table
        self._initialize_table(overwrite)
        
    def _initialize_table(self, overwrite: bool = False):
        """Initialize LanceDB table"""
        schema = pa.schema([
            pa.field("document_name", pa.string()),
            pa.field("chunk_index", pa.int64()),
            pa.field("chunk_id", pa.string()),
            pa.field("compressed_tokens", pa.string()),  # DeepEncoder压缩后的tokens
            pa.field("reconstructed_text", pa.string()),  # 重构的文本
            pa.field("vector", pa.list_(pa.float32(), 768)),  # 文本嵌入向量
            pa.field("metadata", pa.string()),
            pa.field("compression_stats", pa.string()),  # 压缩统计信息
        ])
        
        if self.table_name in self.db.table_names():
            if overwrite:
                self.db.drop_table(self.table_name)
                self.table = self.db.create_table(self.table_name, schema=schema)
                logger.info(f"Recreated table: {self.table_name}")
            else:
                self.table = self.db.open_table(self.table_name)
                logger.info(f"Opened existing table: {self.table_name}")
        else:
            self.table = self.db.create_table(self.table_name, schema=schema)
            logger.info(f"Created new table: {self.table_name}")

    def _compress_with_deepencoder(self, file_path: str) -> Dict[str, Any]:
        """
        使用DeepEncoder压缩文档
        
        Args:
            file_path: 文档路径
            
        Returns:
            压缩结果字典，包含压缩tokens和重构文本
        """
        try:
            # 这里需要根据实际的DeepSeek-OCR API进行调整
            # 假设DeepEncoder有compress和reconstruct方法
            logger.info(f"Compressing document with DeepEncoder: {file_path}")
            
            # 压缩文档到visual tokens
            compressed_result = self.deepencoder_model.compress(
                file_path, 
                compression_ratio=self.compression_ratio
            )
            
            # 重构文本用于embedding
            reconstructed_text = self.deepencoder_model.reconstruct(
                compressed_result['tokens']
            )
            
            compression_stats = {
                "original_size": compressed_result.get('original_size', 0),
                "compressed_size": len(compressed_result['tokens']),
                "compression_ratio": compressed_result.get('actual_ratio', self.compression_ratio),
                "precision": compressed_result.get('precision', 0.0)
            }
            
            return {
                "compressed_tokens": compressed_result['tokens'],
                "reconstructed_text": reconstructed_text,
                "compression_stats": compression_stats
            }
            
        except Exception as e:
            logger.error(f"DeepEncoder compression failed for {file_path}: {str(e)}")
            # 降级到传统OCR
            return self._fallback_ocr(file_path)
    
    def _fallback_ocr(self, file_path: str) -> Dict[str, Any]:
        """降级到传统OCR处理"""
        logger.warning(f"Using fallback OCR for {file_path}")
        # 这里可以集成现有的Docling OCR逻辑
        # 简化示例
        return {
            "compressed_tokens": [],
            "reconstructed_text": f"Fallback OCR text for {file_path}",
            "compression_stats": {"compression_ratio": 1, "precision": 1.0}
        }

    def index(
        self,
        path: Union[str, List[str]],
        recursive: bool = False,
        chunking_strategy: "BaseChunker" = None,
        metadata: Dict[str, str] = None,
        overwrite: bool = False,
        verbose: bool = True,
    ):
        """
        Index documents using DeepEncoder compression
        """
        if overwrite:
            self._initialize_table(overwrite=True)
            
        if chunking_strategy is None:
            chunking_strategy = FixedTokenChunker(chunk_size=512, chunk_overlap=50)
            
        if isinstance(path, str):
            file_paths = [path] if os.path.isfile(path) else []
            if os.path.isdir(path):
                if recursive:
                    file_paths = [
                        os.path.join(root, file)
                        for root, _, files in os.walk(path)
                        for file in files
                        if file.lower().endswith(('.pdf', '.png', '.jpg', '.jpeg'))
                    ]
                else:
                    file_paths = [
                        os.path.join(path, file)
                        for file in os.listdir(path)
                        if file.lower().endswith(('.pdf', '.png', '.jpg', '.jpeg'))
                    ]
        else:
            file_paths = path
            
        logger.info(f"Processing {len(file_paths)} files with DeepEncoder")
        
        for file_path in tqdm(file_paths, desc="Processing files", disable=not verbose):
            self._process_file(file_path, chunking_strategy, metadata, verbose)

    def _process_file(
        self,
        file_path: str,
        chunker: "BaseChunker",
        metadata: Dict[str, str],
        verbose: bool,
    ):
        """处理单个文件"""
        # 使用DeepEncoder压缩
        compression_result = self._compress_with_deepencoder(file_path)
        
        # 对重构的文本进行分块
        chunks = chunker.chunk(compression_result["reconstructed_text"])
        logger.info(f"Generated {len(chunks)} chunks for file: {file_path}")
        
        # 生成文本嵌入
        embeddings = self.text_embedding_model.encode(chunks, show_progress_bar=verbose)
        
        # 准备数据
        data = [
            {
                "document_name": os.path.basename(file_path),
                "chunk_index": i,
                "chunk_id": str(uuid.uuid4()),
                "compressed_tokens": json.dumps(compression_result["compressed_tokens"]),
                "reconstructed_text": chunk,
                "vector": embedding.tolist(),
                "metadata": json.dumps(metadata or {}),
                "compression_stats": json.dumps(compression_result["compression_stats"]),
            }
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]
        
        self.table.add(data)
        logger.info(f"Successfully processed file: {file_path}")

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """搜索相关文档"""
        query_embedding = self.text_embedding_model.encode([query])[0]
        results = (
            self.table.search(
                query_embedding.tolist(),
                query_type="vector",
                vector_column_name="vector",
            )
            .limit(k)
            .to_list()
        )
        
        return [
            {
                "text": result["reconstructed_text"],
                "metadata": json.loads(result["metadata"]),
                "compression_stats": json.loads(result["compression_stats"]),
                "score": result["_distance"],
            }
            for result in results
        ]

    def change_table(self, new_table_name: str):
        """切换表名"""
        self.table_name = new_table_name
        if new_table_name in self.db.table_names():
            self.table = self.db.open_table(new_table_name)
        else:
            self._initialize_table()