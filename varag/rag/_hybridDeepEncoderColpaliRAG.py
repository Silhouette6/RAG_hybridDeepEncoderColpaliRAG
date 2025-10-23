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


class HybridDeepEncoderColpaliRAG:
    """
    混合DeepEncoder + ColPali架构
    结合DeepSeek-OCR的压缩能力和ColPali的视觉检索能力
    """
    
    def __init__(
        self,
        deepencoder_model,  # DeepSeek-OCR DeepEncoder
        colpali_model,      # ColPali model
        colpali_processor,  # ColPali processor
        image_embedding_model: SentenceTransformer,
        db: Union[lancedb.connect, None] = None,
        db_path: str = "~/hybrid_deepencoder_colpali_db",
        table_name: str = "hybrid_deepencoder_colpali_table",
        compression_ratio: int = 10,
        overwrite: bool = False,
    ):
        """
        Initialize Hybrid DeepEncoder + ColPali RAG
        
        Args:
            deepencoder_model: DeepSeek-OCR DeepEncoder model
            colpali_model: ColPali model for visual retrieval
            colpali_processor: ColPali processor
            image_embedding_model: SentenceTransformer for image embeddings
            db: LanceDB connection
            db_path: Database path
            table_name: Table name for storage
            compression_ratio: DeepEncoder compression ratio
            overwrite: Whether to overwrite existing table
        """
        self.deepencoder_model = deepencoder_model
        self.colpali_model = colpali_model
        self.colpali_processor = colpali_processor
        self.image_embedding_model = image_embedding_model
        self.compression_ratio = compression_ratio
        
        if db is None:
            self.db = lancedb.connect(db_path)
        else:
            self.db = db
            
        self.table_name = table_name
        
        # Initialize table
        self._initialize_table(overwrite)
        
    def _initialize_table(self, overwrite: bool = False):
        """Initialize LanceDB table with hybrid schema"""
        schema = pa.schema([
            pa.field("document_name", pa.string()),
            pa.field("page_index", pa.int64()),
            pa.field("page_id", pa.string()),
            # DeepEncoder相关字段
            pa.field("compressed_tokens", pa.string()),
            pa.field("reconstructed_text", pa.string()),
            pa.field("compression_stats", pa.string()),
            # ColPali相关字段
            pa.field("colpali_embeddings", pa.string()),  # 序列化的ColPali嵌入
            pa.field("image_embedding", pa.list_(pa.float32(), 768)),  # 图像嵌入
            pa.field("image_base64", pa.string()),  # 原始图像
            pa.field("metadata", pa.string()),
        ])
        
        if self.table_name in self.db.table_names():
            if overwrite:
                self.db.drop_table(self.table_name)
                self.table = self.db.create_table(self.table_name, schema=schema)
                logger.info(f"Recreated hybrid table: {self.table_name}")
            else:
                self.table = self.db.open_table(self.table_name)
                logger.info(f"Opened existing hybrid table: {self.table_name}")
        else:
            self.table = self.db.create_table(self.table_name, schema=schema)
            logger.info(f"Created new hybrid table: {self.table_name}")

    def _process_with_deepencoder(self, file_path: str) -> Dict[str, Any]:
        """使用DeepEncoder处理文档"""
        try:
            logger.info(f"Processing with DeepEncoder: {file_path}")
            
            # DeepEncoder压缩
            compressed_result = self.deepencoder_model.compress(
                file_path, 
                compression_ratio=self.compression_ratio
            )
            
            # 重构文本
            reconstructed_text = self.deepencoder_model.reconstruct(
                compressed_result['tokens']
            )
            
            # 获取压缩后的图像表示（用于ColPali）
            compressed_images = self.deepencoder_model.get_compressed_images(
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
                "compressed_images": compressed_images,
                "compression_stats": compression_stats
            }
            
        except Exception as e:
            logger.error(f"DeepEncoder processing failed for {file_path}: {str(e)}")
            return self._fallback_processing(file_path)
    
    def _process_with_colpali(self, images: List) -> Dict[str, Any]:
        """使用ColPali处理图像"""
        try:
            logger.info("Processing images with ColPali")
            
            # ColPali嵌入生成
            with torch.no_grad():
                batch_images = self.colpali_processor.process_images(images)
                embeddings = self.colpali_model(**batch_images)
            
            return {
                "colpali_embeddings": embeddings,
                "processed_images": images
            }
            
        except Exception as e:
            logger.error(f"ColPali processing failed: {str(e)}")
            return {"colpali_embeddings": None, "processed_images": images}

    def index(
        self,
        path: Union[str, List[str]],
        recursive: bool = False,
        metadata: Dict[str, str] = None,
        overwrite: bool = False,
        verbose: bool = True,
    ):
        """
        Index documents using hybrid DeepEncoder + ColPali approach
        """
        if overwrite:
            self._initialize_table(overwrite=True)
            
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
            
        logger.info(f"Processing {len(file_paths)} files with Hybrid DeepEncoder + ColPali")
        
        for file_path in tqdm(file_paths, desc="Processing files", disable=not verbose):
            self._process_file(file_path, metadata, verbose)

    def _process_file(
        self,
        file_path: str,
        metadata: Dict[str, str],
        verbose: bool,
    ):
        """处理单个文件的混合流程"""
        # 步骤1: DeepEncoder压缩和文本重构
        deepencoder_result = self._process_with_deepencoder(file_path)
        
        # 步骤2: ColPali视觉处理
        colpali_result = self._process_with_colpali(
            deepencoder_result["compressed_images"]
        )
        
        # 步骤3: 图像嵌入生成
        image_embeddings = self.image_embedding_model.encode(
            deepencoder_result["compressed_images"], 
            show_progress_bar=verbose
        )
        
        # 步骤4: 准备存储数据
        data = []
        for i, (image, img_embedding) in enumerate(zip(
            deepencoder_result["compressed_images"], 
            image_embeddings
        )):
            # 转换图像为base64
            import base64
            import io
            from PIL import Image
            
            if isinstance(image, Image.Image):
                buffer = io.BytesIO()
                image.save(buffer, format='PNG')
                image_base64 = base64.b64encode(buffer.getvalue()).decode()
            else:
                image_base64 = str(image)  # 如果已经是字符串格式
            
            data.append({
                "document_name": os.path.basename(file_path),
                "page_index": i,
                "page_id": str(uuid.uuid4()),
                "compressed_tokens": json.dumps(deepencoder_result["compressed_tokens"]),
                "reconstructed_text": deepencoder_result["reconstructed_text"],
                "compression_stats": json.dumps(deepencoder_result["compression_stats"]),
                "colpali_embeddings": json.dumps(colpali_result["colpali_embeddings"].tolist() if colpali_result["colpali_embeddings"] is not None else []),
                "image_embedding": img_embedding.tolist(),
                "image_base64": image_base64,
                "metadata": json.dumps(metadata or {}),
            })
        
        self.table.add(data)
        logger.info(f"Successfully processed file with hybrid approach: {file_path}")

    def search(self, query: str, k: int = 5, use_colpali: bool = True) -> List[Dict[str, Any]]:
        """
        混合搜索：结合图像嵌入和ColPali late interaction
        
        Args:
            query: 查询文本
            k: 返回结果数量
            use_colpali: 是否使用ColPali进行重排序
            
        Returns:
            搜索结果列表
        """
        # 步骤1: 使用图像嵌入进行粗检索
        query_embedding = self.image_embedding_model.encode([query])[0]
        
        # 获取更多候选结果用于ColPali重排序
        initial_k = k * 3 if use_colpali else k
        
        initial_results = (
            self.table.search(
                query_embedding.tolist(),
                query_type="vector",
                vector_column_name="image_embedding",
            )
            .limit(initial_k)
            .to_list()
        )
        
        if not use_colpali or not initial_results:
            return self._format_results(initial_results[:k])
        
        # 步骤2: ColPali重排序
        try:
            # 生成查询的ColPali嵌入
            query_colpali_embedding = self._get_query_colpali_embedding(query)
            
            # 计算ColPali相似度分数
            scored_results = []
            for result in initial_results:
                colpali_embeddings = json.loads(result["colpali_embeddings"])
                if colpali_embeddings:
                    # 计算late interaction分数
                    colpali_score = self._calculate_late_interaction_score(
                        query_colpali_embedding, 
                        torch.tensor(colpali_embeddings)
                    )
                    result["colpali_score"] = float(colpali_score)
                else:
                    result["colpali_score"] = 0.0
                scored_results.append(result)
            
            # 按ColPali分数排序
            scored_results.sort(key=lambda x: x["colpali_score"], reverse=True)
            
            return self._format_results(scored_results[:k])
            
        except Exception as e:
            logger.error(f"ColPali reranking failed: {str(e)}")
            return self._format_results(initial_results[:k])

    def _get_query_colpali_embedding(self, query: str):
        """生成查询的ColPali嵌入"""
        with torch.no_grad():
            processed_query = self.colpali_processor.process_queries([query])
            query_embedding = self.colpali_model(**processed_query)
        return query_embedding

    def _calculate_late_interaction_score(self, query_embedding, doc_embedding):
        """计算late interaction分数"""
        # 简化的late interaction计算
        # 实际实现需要根据ColPali的具体API调整
        scores = torch.einsum("bd,cd->bc", query_embedding, doc_embedding)
        return torch.max(scores, dim=-1)[0].sum()

    def _format_results(self, results: List[Dict]) -> List[Dict[str, Any]]:
        """格式化搜索结果"""
        formatted_results = []
        for result in results:
            # 解码base64图像
            import base64
            import io
            from PIL import Image
            
            try:
                image_data = base64.b64decode(result["image_base64"])
                image = Image.open(io.BytesIO(image_data))
            except:
                image = None
            
            formatted_results.append({
                "text": result["reconstructed_text"],
                "image": image,
                "metadata": json.loads(result["metadata"]),
                "compression_stats": json.loads(result["compression_stats"]),
                "score": result.get("_distance", 0),
                "colpali_score": result.get("colpali_score", 0),
            })
        
        return formatted_results

    def change_table(self, new_table_name: str):
        """切换表名"""
        self.table_name = new_table_name
        if new_table_name in self.db.table_names():
            self.table = self.db.open_table(new_table_name)
        else:
            self._initialize_table()

    def _fallback_processing(self, file_path: str) -> Dict[str, Any]:
        """降级处理方法"""
        logger.warning(f"Using fallback processing for {file_path}")
        return {
            "compressed_tokens": [],
            "reconstructed_text": f"Fallback text for {file_path}",
            "compressed_images": [],
            "compression_stats": {"compression_ratio": 1, "precision": 1.0}
        }